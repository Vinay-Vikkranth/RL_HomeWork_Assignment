"""
Plot learning curves for Cart-Pole Balance training and evaluation
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict
from config import *
from utils import load_evaluation_results
import pickle


def plot_learning_curves(results_dir: str = RESULTS_DIR, 
                         seeds: List[int] = TRAIN_SEEDS,
                         save_path: str = None):
    """
    Plot learning curves with mean ± std for training and evaluation.
    
    Args:
        results_dir: Directory containing evaluation results
        seeds: List of seeds to plot
        save_path: Path to save the plot (if None, saves to figures_dir)
    """
    print("Loading evaluation results...")
    
    # Load training evaluation results for each seed
    all_training_results = []
    all_eval_steps = []
    
    for seed in seeds:
        results = load_evaluation_results(results_dir, seed)
        if results is None:
            print(f"Warning: No results found for seed {seed}")
            continue
        
        eval_results = results.get('evaluation_results', [])
        if len(eval_results) == 0:
            print(f"Warning: No evaluation data for seed {seed}")
            continue
        
        steps = [r['step'] for r in eval_results]
        rewards = [r['mean_reward'] for r in eval_results]
        stds = [r['std_reward'] for r in eval_results]
        
        all_training_results.append({
            'steps': steps,
            'rewards': rewards,
            'stds': stds
        })
        all_eval_steps.append(steps)
    
    if len(all_training_results) == 0:
        print("Error: No training results found to plot")
        return
    
    # Get common steps (intersection of all seeds)
    if len(all_eval_steps) > 0:
        common_steps = set(all_eval_steps[0])
        for steps in all_eval_steps[1:]:
            common_steps = common_steps.intersection(set(steps))
        common_steps = sorted(list(common_steps))
    else:
        common_steps = []
    
    # Interpolate results to common steps
    interpolated_results = []
    for result in all_training_results:
        steps = result['steps']
        rewards = result['rewards']
        stds = result['stds']
        
        interp_rewards = np.interp(common_steps, steps, rewards)
        interp_stds = np.interp(common_steps, steps, stds)
        
        interpolated_results.append({
            'rewards': interp_rewards,
            'stds': interp_stds
        })
    
    # Calculate mean and std across seeds
    if len(interpolated_results) > 0:
        all_rewards = np.array([r['rewards'] for r in interpolated_results])
        all_stds = np.array([r['stds'] for r in interpolated_results])
        
        mean_rewards = np.mean(all_rewards, axis=0)
        std_rewards = np.std(all_rewards, axis=0)
        mean_std = np.mean(all_stds, axis=0)  # Mean of episode stds
    else:
        print("Error: Could not interpolate results")
        return
    
    # Load final evaluation results (evaluation with seed 10)
    final_eval_results = {}
    for seed in seeds:
        eval_path = os.path.join(results_dir, f"final_eval_seed_{seed}.pkl")
        if os.path.exists(eval_path):
            with open(eval_path, 'rb') as f:
                final_eval_results[seed] = pickle.load(f)
    
    # Create the plot
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot training curve
    ax.plot(common_steps, mean_rewards, 'b-', linewidth=2, label='Training (mean across seeds)')
    ax.fill_between(common_steps, 
                    mean_rewards - std_rewards, 
                    mean_rewards + std_rewards,
                    alpha=0.3, color='blue', label='Training (±std across seeds)')
    
    # Plot final evaluation points
    if len(final_eval_results) > 0:
        eval_rewards = [final_eval_results[seed]['mean_reward'] for seed in seeds if seed in final_eval_results]
        eval_stds = [final_eval_results[seed]['std_reward'] for seed in seeds if seed in final_eval_results]
        
        if len(eval_rewards) > 0:
            final_step = common_steps[-1] if len(common_steps) > 0 else TOTAL_TIMESTEPS
            eval_mean = np.mean(eval_rewards)
            eval_std = np.std(eval_rewards)
            
            ax.errorbar(final_step, eval_mean, yerr=eval_std, 
                       fmt='ro', markersize=10, capsize=5, capthick=2,
                       label=f'Final Evaluation (seed {EVAL_SEED}, mean±std)')
            
            # Also show individual evaluation points
            for seed in seeds:
                if seed in final_eval_results:
                    ax.scatter(final_step, final_eval_results[seed]['mean_reward'], 
                             color='red', alpha=0.5, s=50, zorder=5)
    
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('Episode Reward', fontsize=12)
    ax.set_title(f'Cart-Pole Balance Learning Curve (SAC)\nTraining seeds: {seeds}, Evaluation seed: {EVAL_SEED}', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, 'learning_curve.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")
    
    # Also save as PDF for publication
    pdf_path = save_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight')
    print(f"Plot also saved as PDF to {pdf_path}")
    
    plt.show()


def plot_individual_seeds(results_dir: str = RESULTS_DIR, 
                         seeds: List[int] = TRAIN_SEEDS,
                         save_path: str = None):
    """
    Plot learning curves for individual seeds separately.
    """
    fig, axes = plt.subplots(len(seeds), 1, figsize=(10, 4 * len(seeds)))
    if len(seeds) == 1:
        axes = [axes]
    
    for idx, seed in enumerate(seeds):
        results = load_evaluation_results(results_dir, seed)
        if results is None:
            continue
        
        eval_results = results.get('evaluation_results', [])
        if len(eval_results) == 0:
            continue
        
        steps = [r['step'] for r in eval_results]
        rewards = [r['mean_reward'] for r in eval_results]
        stds = [r['std_reward'] for r in eval_results]
        
        ax = axes[idx]
        ax.plot(steps, rewards, 'b-', linewidth=2, label=f'Seed {seed} (Training)')
        ax.fill_between(steps, 
                       np.array(rewards) - np.array(stds),
                       np.array(rewards) + np.array(stds),
                       alpha=0.3, color='blue')
        
        # Add final evaluation point
        eval_path = os.path.join(results_dir, f"final_eval_seed_{seed}.pkl")
        if os.path.exists(eval_path):
            with open(eval_path, 'rb') as f:
                eval_result = pickle.load(f)
                final_step = steps[-1] if len(steps) > 0 else TOTAL_TIMESTEPS
                ax.errorbar(final_step, eval_result['mean_reward'], 
                           yerr=eval_result['std_reward'],
                           fmt='ro', markersize=8, capsize=4,
                           label=f'Final Eval (seed {EVAL_SEED})')
        
        ax.set_xlabel('Training Steps', fontsize=10)
        ax.set_ylabel('Episode Reward', fontsize=10)
        ax.set_title(f'Seed {seed}', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, 'learning_curve_individual.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Individual plots saved to {save_path}")
    
    plt.show()


def main():
    """Main plotting function"""
    print("Plotting Learning Curves")
    print("="*60)
    
    # Plot combined learning curve
    plot_learning_curves()
    
    # Plot individual seed curves
    plot_individual_seeds()
    
    print("\n" + "="*60)
    print("Plotting completed!")
    print("="*60)


if __name__ == "__main__":
    main()

