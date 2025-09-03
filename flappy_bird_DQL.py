import tensorflow as tf
import numpy as np
import random
from collections import deque
from ple.games.flappybird import FlappyBird
from ple import PLE
import time
import os

MIN_VEL, MAX_VEL = -8, 10
MAX_X, MAX_Y = 288, 512
HALF_X, HALF_Y = MAX_X / 2, MAX_Y / 2
FLAP, NO_FLAP = 0, 1


def time_function_printer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start} seconds.")
        return result
    return wrapper


class FlappyAgentDQN:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = 0.0001     # Lower learning rate for stability
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 128     # Keep batch size a multiple of 2, because the cpu works faster that way
        self.memory = deque(maxlen=10000)
        self.q_network = self._build_network()
        self.target_network = self._build_network()
        self.update_target_network()
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)


    def _build_network(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.state_size,)),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(self.action_size, activation='linear')
        ])

        return model


    def update_target_network(self):
        self.target_network.set_weights(self.q_network.get_weights())


    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))


    def act(self, state):

        if np.random.rand() <= self.epsilon:
            return random.choice([FLAP, NO_FLAP])
        
        q_values = self.q_network.predict(np.array([state]), verbose=0)[0]
        return np.argmax(q_values)


    def experience_replay(self):
        if len(self.memory) < self.batch_size:
            return

        # Sample a minibatch from memory and unpack it
        minibatch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*minibatch)

        # Convert batches to tensors
        state_batch = tf.convert_to_tensor(np.array(states), dtype=tf.float32)
        action_batch = tf.convert_to_tensor(np.array(actions), dtype=tf.int32)
        reward_batch = tf.convert_to_tensor(np.array(rewards), dtype=tf.float32)
        next_state_batch = tf.convert_to_tensor(np.array(next_states), dtype=tf.float32)
        done_batch = tf.convert_to_tensor(np.array(dones), dtype=tf.bool)

        # Get target and current Q-values in a single batch predict call
        target_q_values = self.target_network(next_state_batch, training=False)
        max_next_q_values = tf.reduce_max(target_q_values, axis=1)

        # Calculate target for the chosen actions
        target_values = reward_batch + self.gamma * max_next_q_values * (1 - tf.cast(done_batch, tf.float32))

        # Compute the Q-values for the chosen actions
        with tf.GradientTape() as tape:
            q_values = self.q_network(state_batch)
            # Gather Q-values for actions taken
            q_values_selected = tf.reduce_sum(
                q_values * tf.one_hot(action_batch, q_values.shape[1]), axis=1
            )

            # Compute loss
            loss = tf.reduce_mean(tf.square(target_values - q_values_selected))

        # Apply gradients
        gradients = tape.gradient(loss, self.q_network.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.q_network.trainable_variables))


    def experience_replay_old(self):
        """
        Trains the Q-network using the replay buffer.
        
        The replay buffer stores the experiences (state, action, reward, next_state, done)
        and samples a batch of experiences to train the Q-network.
        
        We do this to break the correlation between the experiences and stabilize the training.
        """

        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)

        batch = list(zip(*minibatch))

        state_batch = tf.convert_to_tensor(np.array(batch[0]), dtype=tf.float32)
        action_batch = tf.convert_to_tensor(np.array(batch[1]), dtype=tf.int32)
        reward_batch = tf.convert_to_tensor(np.array(batch[2]), dtype=tf.float32)
        next_state_batch = tf.convert_to_tensor(np.array(batch[3]), dtype=tf.float32)
        done_batch = tf.convert_to_tensor(np.array(batch[4]), dtype=tf.bool)

        target_q_values = self.target_network.predict(next_state_batch, verbose=0, batch_size=self.batch_size)
        q_values = self.q_network.predict(state_batch, verbose=0, batch_size=self.batch_size)
        max_next_q_values = np.max(target_q_values, axis=1)

        for i in range(self.batch_size):
            if done_batch[i]:
                q_values[i][action_batch[i]] = reward_batch[i]
            else:
                q_values[i][action_batch[i]] = reward_batch[i] + self.gamma * max_next_q_values[i]

        # train the q network using the modified q_values array
        self.q_network.fit(state_batch, q_values, batch_size=self.batch_size, verbose=0, epochs=1) # only 1 pass through

    def decay_epsilon(self):
        """Decays the epsilon value after each episode."""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            

    def policy(self, state):
        state = self.normalize_state(state)
        q_values = self.q_network.predict(np.array([state]), verbose=0)[0]
        return np.argmax(q_values)


    def normalize(self, x, min_x, max_x):
        # return 2 * (x - min_x)/(max_x - min_x) - 1    # Normalize between -1 and 1
        return (x - min_x) / (max_x - min_x)            # Normalize between 0 and 1


    def normalize_state(self, state):
        # Clamp state values between min and max (because of some bug in the environment)
        vel = int(max(min(MAX_VEL, state["player_vel"]), MIN_VEL))
        player_y = int(max(min(MAX_Y, state["player_y"]), 0))
        x_dist_next = int(max(min(MAX_X, state["next_pipe_dist_to_player"]), 0))
        y_top_next = int(max(min(MAX_Y, state["next_pipe_top_y"]), 0))
        y_bottom_next = int(max(min(MAX_Y, state["next_pipe_bottom_y"]), 0)) - 20
        x_dist_next_next = int(max(min(MAX_X, state["next_next_pipe_dist_to_player"]), 0))
        y_top_next_next = int(max(min(MAX_Y, state["next_next_pipe_top_y"]), 0))
        y_bottom_next_next = int(max(min(MAX_Y, state["next_next_pipe_bottom_y"]), 0)) - 20

        player_vel = self.normalize(vel, MIN_VEL, MAX_VEL)
        player_y = self.normalize(player_y, 0, MAX_Y)
        next_pipe_dist_to_player = self.normalize(x_dist_next, 0, MAX_X)
        next_pipe_top_y = self.normalize(y_top_next, 0, MAX_Y)
        next_pipe_bottom_y = self.normalize(y_bottom_next, 0, MAX_Y)
        next_next_pipe_dist_to_player = self.normalize(x_dist_next_next, 0, MAX_X)
        next_next_pipe_top_y = self.normalize(y_top_next_next, 0, MAX_Y)
        next_next_pipe_bottom_y = self.normalize(y_bottom_next_next, 0, MAX_Y)

        return np.array([
                player_y,
                player_vel,
                next_pipe_dist_to_player,
                next_pipe_top_y,
                next_pipe_bottom_y,
                next_next_pipe_dist_to_player,
                next_next_pipe_top_y,
                next_next_pipe_bottom_y
        ])
        
 

@time_function_printer
def train(nb_episodes: int, agent: FlappyAgentDQN, frame_cap: int = 100000, verbose=False):
    reward_values = {"positive": 1.0, "tick": 0.02, "loss": -10.0}
    env = PLE(FlappyBird(), fps=30, display_screen=False, force_fps=True, reward_values=reward_values)
    env.init()
    
    target_network_update_frequency = 100

    frame_count = 0
    score = 0
    score_arr = []
    start_train = time.time()
    start_time = time.time()
    tot_episodes = nb_episodes
    frames_this_episode = 0

    while frame_count < frame_cap:
        frame_count += 1
        frames_this_episode += 1
        state = env.game.getGameState()
        state = agent.normalize_state(state)
        action = agent.act(state)
        reward = env.act(env.getActionSet()[action])
        next_state = env.game.getGameState()
        next_state = agent.normalize_state(next_state)
        end = env.game_over()
        agent.remember(state, action, reward, next_state, end)
        state = next_state
        score += reward

        agent.experience_replay()   # This should be called every frame

        if frame_count % target_network_update_frequency == 0:
            agent.update_target_network()

        if end:
            if verbose:
                print(f"Episode {tot_episodes-nb_episodes}/{tot_episodes} Reward: {score} Frame: {frame_count}/{frame_cap} Epsilon: {agent.epsilon} Time: {time.time() - start_time}")
            start_time = time.time()
            agent.decay_epsilon()
            env.reset_game()
            nb_episodes -= 1
            score_arr.append(score)
            score = 0
    
    if verbose:
        print(f"Training took {time.time() - start_train} seconds.")


def init_tensorflow():
    print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
    print("TensorFlow Version:", tf.__version__)
    
    # gpu setup code from https://www.tensorflow.org/guide/gpu
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"USING GPUs: {gpus}")
        try:
            # Currently, memory growth needs to be the same across GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                logical_gpus = tf.config.list_logical_devices('GPU')
                print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print(e)

def main():
    with tf.device('cpu:0'):
        #init_tensorflow() # use if using gpu
        state_size = 8  # player_y, next_pipe_top_y, next_pipe_dist_to_player, player_vel, next_pipe_bottom_y, next_next_pipe_dist_to_player, next_next_pipe_top_y, next_next
        action_size = 2  # FLAP or NO_FLAP
        agent = FlappyAgentDQN(state_size, action_size)

        load = True

        offset = 0
        if load:
            offset = 5
            path = f'q_tables' + os.sep + f'flappy_bird_DQN_{offset*10000}.keras'
            agent.q_network = tf.keras.models.load_model(path)
            print(f"-------Loaded model from {path}")

        frame_step = 10000
        frames = []
        scores = []
        for i in range(100):
            i += 1 + offset
            print(f"Training up to {frame_step * (i)} frames")
            train(nb_episodes=5000, agent=agent, frame_cap=frame_step)
            agent.q_network.save(f'q_tables' + os.sep + f'flappy_bird_DQN_{frame_step * (i)}.keras')


            print(frames)
            print(scores)
            # save agent:


if __name__ == "__main__":
    main()
