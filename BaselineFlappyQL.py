from ple.games.flappybird import FlappyBird
from ple import PLE
import random
import numpy as np
import pandas as pd
import scipy as sp
import time
import matplotlib.pyplot as plt

MIN_VEL, MAX_VEL = -8, 10
MIN_X, MIN_Y = 0, 0
MAX_X, MAX_Y = 288, 512
FLAP, NO_FLAP = 0, 1


class FlappyAgentQL:
    def __init__(self, state_interval:int = 20):
        self.learning_rate = 0.01

        self.epsilon = 1
        self.min_epsilon = 0.1
        self.decay_rate = 0.995

        self.discount = 0.99    # Keep gamma < 1

        self.np = np
        self.state_interval = state_interval
        self.min_y = MIN_Y
        self.max_y = MAX_Y
        self.min_x = MIN_X
        self.max_x = MAX_X
        self.min_vel = MIN_VEL
        self.max_vel = MAX_VEL
        self.actions = [FLAP, NO_FLAP]
        self.state_size = 20
        
        self.action_space = [FLAP,NO_FLAP]

        self.Q = {}

    def update_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay_rate)

    def init_q_values(self, s):
        if not self.Q.get((s, FLAP)):
            self.Q[(s, FLAP)] = 1.0
            self.Q[(s, NO_FLAP)] = 1.0

    def init_bug_fix(self):
        self.max_vel = 10
        self.min_vel = -8
        self.max_y = 512
        self.min_y = 0
        self.max_x = 288
        self.min_x = 0

    
    def init_state_intervals(self, interval:int):
        """
        Discretizing the state space into the 15 intervals, except for vel_interval, which is from -8 to 10
        """
        self.y_intervals = np.linspace(self.min_y, self.max_y, interval)
        self.top_y_intervals = np.linspace(self.min_y, self.max_y, interval)
        self.dist_intervals = np.linspace(0, self.max_x, interval)
        self.vel_intervals = range(MIN_VEL, MAX_VEL)

    
    def discretize_state(self, state):
       
        x_dist = int(self.state_size * np.floor(state["next_pipe_dist_to_player"] / self.state_size))
        y_dist = int(self.state_size * np.floor((state["next_pipe_bottom_y"] - state["player_y"]) / self.state_size))
        velocity = int(max(min(self.max_vel, state["player_vel"]), self.min_vel))

        # Map values to finer intervals
        y_dist = int(self.state_size * np.floor(y_dist / self.state_size))
        x_dist = int(self.state_size * np.floor(x_dist / self.state_size))
        
        # Initialize Q-values if this state is new
        self.init_q_values(state := (x_dist, y_dist, velocity))


        return state
    
    
    def reward_values(self):
        """ returns the reward values used for training
        
            Note: These are only the rewards used for training.
            The rewards used for evaluating the agent will always be
            1 for passing through each pipe and 0 for all other state
            transitions.
        """
        return {"positive": 1, "tick": 0.01, "loss": -5.0}
    
    
    def observe(self, s1, a, r, s2, end):
        s1 = self.discretize_state(s1)
        s2 = self.discretize_state(s2)
       
        self.update_q_value(s1, s2, a, r, end) # added end
            
    
    def update_q_value(self, state, new_state, action, reward, end):
        """
        state: (player_y, next_pipe_top_y, next_pipe_dist_to_player, player_vel)
        
        q_val formula: q(s,a) = q(s,a) + alpha * (reward + gamma * max(q(s',a')) - q(s,a))
        """

        max_expected_reward = max(self.Q[(new_state, FLAP)], self.Q[(new_state, NO_FLAP)]) if not end else 0
        self.Q[(state, action)] = self.Q[(state, action)] + self.learning_rate * (reward + self.discount * max_expected_reward - self.Q[(state, action)])


    def training_policy(self, state, verbose:bool = True):
     
        if self.np.random.uniform(0,1) < self.epsilon:
            action = self.np.random.choice(self.action_space)
        else:
            action = self.policy(state, False)
            
        if verbose:
            print("game state: %s" % state)
        
        return action
        
        
        

    def policy(self, state, verbose=True):
        """ 
        Returns the index of the action that should be done in state when training is completed.
        Possible actions in Flappy Bird are 0 (flap the wing) or 1 (do nothing).

        policy is called once per frame in the game (30 times per second in real-time)
        and needs to be sufficiently fast to not slow down the game.
        """
        if verbose:
            print("state: %s" % state)
            
        disc_state = self.discretize_state(state)

        if self.Q[disc_state, FLAP] > self.Q[disc_state, NO_FLAP]:
            return FLAP
        elif self.Q[disc_state, FLAP] < self.Q[disc_state, NO_FLAP]:
            return NO_FLAP
        
        return random.randint(FLAP, NO_FLAP)


def run_game(nb_episodes, agent:FlappyAgentQL, testing = False):
    """ Runs nb_episodes episodes of the game with agent picking the moves.
        An episode of FlappyBird ends with the bird crashing into a pipe or going off screen.
    """

    reward_values = {"positive": 1.0, "negative": 0.0, "tick": 0.0, "loss": 0.0, "win": 0.0}

    force_fps = False
    display_screen = True
    if testing:
        force_fps = True
        display_screen = False
    
    env = PLE(FlappyBird(), fps=30, display_screen=display_screen, force_fps=force_fps, rng=None,
            reward_values = reward_values)

    env.init()

    score = 0
    mean_score = 0
    tot_episodes = nb_episodes
    while nb_episodes > 0:

        action = agent.policy(env.game.getGameState(), False)

        # step the environment
        reward = env.act(env.getActionSet()[action])


        score += reward
        
        # reset the environment if the game is over
        if env.game_over():
            # print("score for this episode: %d" % score)
            env.reset_game()
            nb_episodes -= 1
            mean_score += score
            score = 0
    
    
    return mean_score / tot_episodes

def train(nb_episodes:int, agent:FlappyAgentQL, frames:int=10000):
    reward_values = agent.reward_values()
    env = PLE(FlappyBird(), fps=30, display_screen=False, force_fps=True, rng=None,
            reward_values = reward_values)
    env.init()

    score = 0
    tot_episodes = nb_episodes
    score_arr = []
    tot_frames = frames
    while tot_frames > 0:
        # pick an action
        state = env.game.getGameState()
        action = agent.training_policy(state, False)

        # step the environment
        reward = env.act(env.getActionSet()[action])

        # let the agent observe the current state transition
        newState = env.game.getGameState()
        agent.observe(state, action, reward, newState, env.game_over())
        tot_frames -= 1
        score += reward
        # reset the environment if the game is over
        if env.game_over():
            score_arr.append(score)
            env.reset_game()
            nb_episodes -= 1
            score = 0
            if not nb_episodes % 100:
                print(f"Number of episodes: {nb_episodes}")
            
            agent.update_epsilon()
        
            if tot_frames <= 0:
                break
        
    

    filename = f"q_tables\q_table_EP_{tot_episodes}_FRAMES_{frames}_SCOREM{np.mean(score_arr)}_{time.strftime('%Y_%m_%d-%H_%M')}.npy"
    np.save(filename, agent.Q)
    print(f"Saved q_table as {filename}")


def main():
    load = False
    if load:
        agent = FlappyAgentQL()
        agent.Q = np.load(r"q_tables\q_table_EP_5000_FRAMES_100000_2024_11_02-00_04.npy", allow_pickle=True).item()
        scores = run_test_episodes(agent, nb_episodes=100)
        plot_scores(scores)
        print(f"Mean score: {np.mean(scores)}")
        
    else:
        agent = FlappyAgentQL()

        means = []
        frame_counts = []
        mean_frames = []
        for i in range(100):
            frames = 10000
            print(f"Training at {frames * i} frames")
            train(nb_episodes=5000, agent=agent, frames = frames)

            mean_score = run_game(10, agent, testing=True)
            means.append(mean_score)
            frame_counts.append(frames * i)


            print(f"Mean score: {mean_score}")
        plot_mean_per_frame(means, frame_counts)
        scores = run_test_episodes(agent, nb_episodes=100)
        plot_scores(scores)

        print("Mean scores: ", means)
        print("Frame counts: ", frame_counts)
        

def run_test_episodes(agent, nb_episodes=100):
    scores = []
    for _ in range(nb_episodes):
        score = run_game(1, agent, testing=True)
        scores.append(score)
    return scores

def plot_mean_per_frame(means, frame_counts):
    plt.figure(figsize=(10, 6))
    plt.plot(frame_counts, means, marker="o", linestyle="-", label="Mean Score per 10,000 Frames")
    plt.xlabel("Frame Count")
    plt.ylabel("Mean Score")
    plt.title("Mean Score Progress per 10,000 Frames")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_scores(scores):
    plt.figure(figsize=(10, 6))
    plt.plot(scores, label="Score per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Score")
    plt.title("Agent Performance over 100 Test Episodes")
    plt.legend()
    plt.show()
        

if __name__ == "__main__":
    main()
 