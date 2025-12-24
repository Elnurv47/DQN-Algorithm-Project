from dqn_agent import DQNAgent
import torch
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
import os
import time
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

def train_dqn(agent, env, behavior_name, state_size, max_steps=500000, max_episodes=None, gamma=0.99, training_name="default", writer=None):
    try:
        if writer is None:
            print("ERROR: Writer is None! TensorBoard logging will not work!")
            print("Please check that SummaryWriter is created and passed to train_dqn()")
        else:
            print(f"✓ Writer verified: {writer.log_dir}")
            try:
                writer.add_scalar('test/connection', 1.0, 0)
                writer.flush()
                print(f"✓ Writer test log successful")
            except Exception as e:
                print(f"WARNING: Writer test failed: {e}")
                print("Will continue attempting to log - errors will be reported")
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        if not os.path.exists('models'):
            os.makedirs('models')

        best_reward = float('-inf')
        episode_rewards = []
        total_steps = 0
        episode = 0
        
        print(f"\n=== DQN Training Hyperparameters (Matching Hybrid Model) ===")
        print(f"OBS_SIZE: {state_size}")
        print(f"ACTION_SIZE: {agent.action_size}")
        print(f"HIDDEN_SIZE: 128")
        print(f"LR_Q: {agent.learning_rate}")
        print(f"GAMMA: {gamma}")
        if max_episodes is not None:
            print(f"MAX_EPISODES: {max_episodes:,} (primary stopping condition)")
            print(f"MAX_STEPS: {max_steps:,} (safety limit)")
            print(f"Training will run until {max_episodes:,} episodes are reached (or {max_steps:,} steps)")
        else:
            print(f"MAX_STEPS: {max_steps:,} (primary stopping condition)")
            print(f"Training will run until {max_steps:,} steps are reached")
        print(f"Batch Size: {agent.batch_size}")
        print(f"Buffer Size: {agent.buffer_size}")
        print(f"Epsilon: {agent.epsilon} (decay: {agent.epsilon_decay})")
        print(f"Note: CLIP_EPS, UPDATE_EPOCHS, TRAJECTORY_LENGTH are PPO-specific")
        print(f"=============================================================\n")

        if writer is not None:
            try:
                writer.add_scalar('training/initialized', 1.0, 0)
                writer.add_scalar('hyperparameters/learning_rate', agent.learning_rate, 0)
                writer.add_scalar('hyperparameters/gamma', gamma, 0)
                writer.add_scalar('hyperparameters/max_steps', max_steps, 0)
                if max_episodes is not None:
                    writer.add_scalar('hyperparameters/max_episodes', max_episodes, 0)
                writer.flush()
                print(f"✓ TensorBoard logging initialized and verified")
                print(f"  Log directory: {writer.log_dir}")
            except Exception as e:
                print(f"ERROR: Failed to initialize logging: {e}")
                import traceback
                traceback.print_exc()

        while total_steps < max_steps and (max_episodes is None or episode < max_episodes):
            try:
                env.reset()
                episode_total_reward = 0
                steps_in_episode = 0
                
                while True:
                    decision_steps, terminal_steps = env.get_steps(behavior_name)
                    if len(decision_steps.agent_id) > 0:
                        break
                    env.step()
                
                agent_id = decision_steps.agent_id[0]
                obs_np = decision_steps[agent_id].obs[0]
                obs = torch.tensor(obs_np, dtype=torch.float32, device=device)
                
                if episode == 0 or episode % 10 == 0:
                    print(f"\n=== Episode {episode + 1} Started ===")
                    print(f"Initial State: {obs_np}")
                
                done = False
                
                while not done and total_steps < max_steps and (max_episodes is None or episode < max_episodes):
                    obs_np_for_action = obs.cpu().numpy()
                    action = agent.act(obs_np_for_action)
                    
                    action_tuple = ActionTuple(discrete=np.array([[action]], dtype=np.int32))
                    env.set_actions(behavior_name, action_tuple)
                    env.step()
                    
                    next_decision_steps, next_terminal_steps = env.get_steps(behavior_name)
                    
                    if agent_id in next_terminal_steps:
                        reward = next_terminal_steps[agent_id].reward
                        done = True
                        next_obs_np = next_terminal_steps[agent_id].obs[0]
                        next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                    
                    elif agent_id in next_decision_steps:
                        reward = next_decision_steps[agent_id].reward
                        done = False
                        next_obs_np = next_decision_steps[agent_id].obs[0]
                        next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                    else:
                        total_steps += 1
                        if total_steps % 100 == 0:
                            print(f"Warning: Agent {agent_id} not found in decision or terminal steps at step {total_steps}")
                        env.step()
                        continue
                    
                    obs_np_cpu = obs.cpu().numpy()
                    next_obs_np_cpu = next_obs.cpu().numpy()
                    agent.remember(obs_np_cpu, action, reward, next_obs_np_cpu, done)
                    
                    if total_steps % agent.train_frequency == 0:
                        loss = agent.train()
                    else:
                        loss = None
                    
                    agent.decay_epsilon()
                    
                    obs = next_obs
                    episode_total_reward += reward
                    steps_in_episode += 1
                    total_steps += 1
                    
                    if writer is not None:
                        try:
                            writer.add_scalar('env/steps', total_steps, total_steps)
                            writer.add_scalar('reward/step', reward, total_steps)
                            writer.add_scalar('reward/episode_cumulative', episode_total_reward, total_steps)
                            writer.add_scalar('agent/epsilon', agent.epsilon, total_steps)
                            writer.add_scalar('episode/steps_in_episode', steps_in_episode, total_steps)
                            if loss is not None:
                                writer.add_scalar('training/loss', loss, total_steps)
                            writer.add_scalar('training/replay_buffer_size', len(agent.memory), total_steps)
                            writer.flush()
                            if total_steps <= 5:
                                print(f"[DEBUG] Logged step {total_steps} to TensorBoard")
                        except Exception as log_error:
                            print(f"ERROR: Logging failed at step {total_steps}: {log_error}")
                            import traceback
                            traceback.print_exc()
                    else:
                        if total_steps == 1:
                            print("WARNING: Writer is None - no logging will occur!")
                
                episode_rewards.append(episode_total_reward)
                
                avg_last_100_episodes = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else episode_total_reward
                avg_last_10_episodes = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else episode_total_reward
                progress_pct = (total_steps / max_steps) * 100
                
                if writer is not None:
                    try:
                        writer.add_scalar('reward/episode_total', episode_total_reward, episode)
                        writer.add_scalar('reward/episode_total_steps', episode_total_reward, total_steps)
                        writer.add_scalar('reward/avg_last_100_episodes', avg_last_100_episodes, episode)
                        writer.add_scalar('reward/avg_last_10_episodes', avg_last_10_episodes, episode)
                        writer.add_scalar('episode/length', steps_in_episode, episode)
                        writer.add_scalar('episode/length_steps', steps_in_episode, total_steps)
                        writer.add_scalar('agent/epsilon_episode', agent.epsilon, episode)
                        writer.add_scalar('training/progress_percent', progress_pct, episode)
                        writer.flush()
                        if episode < 3:
                            print(f"[DEBUG] Logged episode {episode} to TensorBoard (reward: {episode_total_reward:.2f})")
                    except Exception as log_error:
                        print(f"ERROR: Episode logging failed at episode {episode}: {log_error}")
                        import traceback
                        traceback.print_exc()
                else:
                    if episode == 0:
                        print("WARNING: Writer is None - episode logging will not occur!")
                
                episode += 1
                
                print_every_n_episodes = 10
                print_every_n_steps = 1000
                
                should_print = (episode % print_every_n_episodes == 0) or (total_steps % print_every_n_steps == 0) or (episode == 1)
                
                if should_print:
                    remaining_steps = max_steps - total_steps
                    
                    if len(episode_rewards) > 1:
                        avg_episode_length = np.mean([len(episode_rewards)]) if len(episode_rewards) > 0 else steps_in_episode
                    else:
                        avg_episode_length = steps_in_episode
                    
                    if total_steps > 0 and len(episode_rewards) > 0:
                        steps_per_episode = total_steps / len(episode_rewards)
                        remaining_episodes_estimate = remaining_steps / steps_per_episode if steps_per_episode > 0 else 0
                    else:
                        remaining_episodes_estimate = 0
                    
                    print(f"\n{'='*70}")
                    print(f"Steps: {total_steps:,}/{max_steps:,} ({progress_pct:.1f}%) | Episode: {episode}")
                    print(f"{'='*70}")
                    print(f"  Episode Reward: {episode_total_reward:.2f}")
                    print(f"  Episode Length: {steps_in_episode} steps")
                    print(f"  Avg Reward (Last 10): {avg_last_10_episodes:.2f}")
                    print(f"  Avg Reward (Last 100): {avg_last_100_episodes:.2f}")
                    print(f"  Best Reward So Far: {best_reward:.2f}")
                    print(f"  Epsilon: {agent.epsilon:.4f}")
                    print(f"  Replay Buffer: {len(agent.memory):,}/{agent.buffer_size:,} ({len(agent.memory)/agent.buffer_size*100:.1f}% full)")
                    print(f"  Remaining Steps: {remaining_steps:,}")
                    if remaining_episodes_estimate > 0:
                        print(f"  Estimated Remaining Episodes: ~{remaining_episodes_estimate:.0f}")
                    print(f"{'='*70}\n")
                
                if episode_total_reward > best_reward:
                    best_reward = episode_total_reward
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    model_path = f'models/{training_name}_best_{timestamp}.pth'
                    agent.save(model_path)
                    print(f"New best model saved with reward: {best_reward:.2f}")
                
                if total_steps % 100000 == 0:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    checkpoint_path = f'models/{training_name}_checkpoint_{total_steps}_{timestamp}.pth'
                    agent.save(checkpoint_path)
                    print(f"Checkpoint saved at step {total_steps}")

            except Exception as e:
                print(f"Error during episode {episode}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_model_path = f'models/{training_name}_final_{timestamp}.pth'
        agent.save(final_model_path)
        if writer is not None:
            try:
                writer.flush()
                writer.close()
                print(f"✓ TensorBoard writer closed successfully")
            except Exception as e:
                print(f"Warning: Error closing writer: {e}")
        print(f"\nTraining completed!")
        print(f"Training name: {training_name}")
        print(f"Total episodes: {episode}" + (f"/{max_episodes}" if max_episodes is not None else ""))
        print(f"Total steps: {total_steps:,}/{max_steps:,}")
        if max_episodes is not None and episode >= max_episodes:
            print(f"Stopped at: Max episodes reached ({max_episodes:,} episodes)")
        else:
            print(f"Stopped at: Max steps reached ({max_steps:,} steps)")
        print(f"Best reward achieved: {best_reward:.2f}")
        print(f"Final model saved at: {final_model_path}")
        if episode_rewards:
            print(f"Average reward over last 100 episodes: {np.mean(episode_rewards[-100:]):.2f}")
            print(f"Average episode length: {np.mean([len(episode_rewards)]) if episode_rewards else 0:.1f} steps")
        print("To view training metrics, run: tensorboard --logdir=logs")

    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

try:
    print("Attempting to connect to Unity Editor...")
    
    engine_configuration_channel = EngineConfigurationChannel()
    engine_configuration_channel.set_configuration_parameters(
        time_scale=5.0,
        target_frame_rate=1
    )
    
    env = UnityEnvironment(
        file_name=None,
        base_port=5004,
        timeout_wait=30,
        side_channels=[engine_configuration_channel]
    )
    print("Successfully connected to Unity Editor!")
    
    env.reset()
    
    while True:
        behavior_names = list(env.behavior_specs.keys())
        if len(behavior_names) > 0:
            behavior_name = behavior_names[0]
            break
    
    print(f"Connected to behavior: {behavior_name}")
    
    spec = env.behavior_specs[behavior_name]
    
    state_size = spec.observation_specs[0].shape[0]
    action_size = spec.action_spec.discrete_branches[0]
    
    print(f"State size: {state_size}, Action size: {action_size}")
    
    if state_size != 6:
        print(f"Warning: Expected state size 6 for FlappyBird, got {state_size}")
    
    if action_size != 2:
        print(f"Warning: Expected action size 2 for FlappyBird, got {action_size}")
    
    decision_steps, terminal_steps = env.get_steps(behavior_name)
    if len(decision_steps) > 0:
        initial_obs = decision_steps.obs[0][0]
        print(f"\n=== Initial Environment State ===")
        print(f"Initial Observation Shape: {initial_obs.shape}")
        print(f"Initial Observation Values: {initial_obs}")
        print(f"Observation Type: {type(initial_obs)}")
        print(f"Observation Dtype: {initial_obs.dtype}")
    
    agent = DQNAgent(state_size, action_size)
    print(f"\n=== DQN Agent Initialized ===")
    print(f"Agent Device: {agent.device}")
    print(f"Agent Epsilon: {agent.epsilon}")
    print(f"Agent Learning Rate: {agent.learning_rate}")
    
    if not os.path.exists('logs'):
        os.makedirs('logs')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    training_name = input("Enter a name for this training run (e.g., 'dqn_v1', 'experiment_1'): ").strip()
    if not training_name:
        training_name = f"training_{timestamp}"
    
    log_dir = f'logs/{training_name}_{timestamp}'
    writer = None
    try:
        print(f"\nCreating TensorBoard writer...")
        print(f"  Log directory: {log_dir}")
        writer = SummaryWriter(log_dir)
        # Test the writer immediately with multiple writes
        writer.add_scalar('test/writer_initialization', 1.0, 0)
        writer.add_scalar('test/writer_test_2', 2.0, 1)
        writer.add_scalar('test/writer_test_3', 3.0, 2)
        writer.flush()
        print(f"✓ TensorBoard writer created and tested successfully")
        print(f"  Writer object: {writer}")
        print(f"  Writer log_dir: {writer.log_dir}")
        print(f"  Writer type: {type(writer)}")
        print(f"  View with: tensorboard --logdir=logs")
        print(f"  Or specifically: tensorboard --logdir={log_dir}")
        print(f"  Then open: http://localhost:6006\n")
    except Exception as e:
        print(f"ERROR: Failed to create SummaryWriter: {e}")
        import traceback
        traceback.print_exc()
        writer = None
        print("Continuing without TensorBoard logging...\n")
    
    if writer is None:
        print("CRITICAL ERROR: Writer is None - training will run without logging!")
    else:
        print(f"✓ Writer verified before training: {writer.log_dir}")
    
    train_dqn(agent, env, behavior_name, state_size, max_steps=500000, max_episodes=10, training_name=training_name, writer=writer)

except Exception as e:
    print(f"Error connecting to Unity Editor: {str(e)}")
    import traceback
    traceback.print_exc()
    raise
