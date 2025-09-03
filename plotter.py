import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os
from ple.games.flappybird import FlappyBird
from ple import PLE
from turnin.flappy_bird_DQL import FlappyAgentDQN
import tensorflow as tf
import time


def time_function_printer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start} seconds.")
        return result
    return wrapper


def load_agent(agent_path):
    model = tf.keras.models.load_model(agent_path)
    state_size = 8  # player_y, next_pipe_top_y, next_pipe_dist_to_player, player_vel, next_pipe_bottom_y, next_next_pipe_dist_to_player, next_next_pipe_top_y, next_next
    action_size = 2  # FLAP or NO_FLAP
    agent = FlappyAgentDQN(state_size, action_size)
    agent.q_network = model
    
    return agent

@time_function_printer
def run_game(nb_episodes, agent, testing = False):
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
        # pick an action
        action = agent.policy(env.game.getGameState())

        # step the environment
        reward = env.act(env.getActionSet()[action])
        score += reward
        
        # reset the environment if the game is over
        if env.game_over():
            env.reset_game()
            nb_episodes -= 1
            mean_score += score
            score = 0
        
    return mean_score / tot_episodes


def plot_learning_curve(frame_counts, scores):
    plt.plot(frame_counts, scores)
    plt.title("Flappy Bird DQN Learning Curve")
    plt.xlabel("Number of Frames")
    plt.ylabel("Average Score")
    plt.show()
    
    
def plot_dql_test_scores(test_scores):
    agent = load_agent("flappy_bird_DQN_1200000.keras")
    test_scores = []
    for i in range(100):
        test_scores.append(run_game(1, agent, testing=True))
    
    print(f"Mean score: {np.mean(test_scores)}")
    sns.histplot(test_scores)
    plt.title("Flappy Bird DQN Test Scores")
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.show()
    

def plot_dlq_learning_curve():
    mean_scores = []
    frame_counts = []
    parent_dir = "q_tables"
    num_files = len(os.listdir(parent_dir))
    
    for i in range(num_files):
        agent = load_agent(f"{parent_dir}{os.sep}flappy_bird_DQN_{(i+1) * 10000}.keras")
        print(f"\nAgent {i+1} loaded, running test")
        mean_score = run_game(25, agent, testing=True)
        print(f"Mean score: {mean_score}")
        mean_scores.append(mean_score)
        frame_counts.append(10000 * (i+1))

    plot_learning_curve(frame_counts, mean_scores)


def main():
    plot_dlq_learning_curve()
     
    
    
    


if __name__ == "__main__":
    main()
