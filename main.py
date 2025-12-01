"""
Main script to run the complete Cart-Pole Balance training and evaluation workflow
"""
import argparse
from train import main as train_main
from evaluate import main as eval_main
from plot_results import main as plot_main


def main():
    """Main workflow function"""
    parser = argparse.ArgumentParser(description='Cart-Pole Balance using SAC')
    parser.add_argument('--mode', type=str, default='all',
                       choices=['train', 'evaluate', 'plot', 'all'],
                       help='Mode to run: train, evaluate, plot, or all')
    
    args = parser.parse_args()
    
    if args.mode == 'train' or args.mode == 'all':
        print("\n" + "="*60)
        print("STEP 1: TRAINING")
        print("="*60)
        train_main()
    
    if args.mode == 'evaluate' or args.mode == 'all':
        print("\n" + "="*60)
        print("STEP 2: EVALUATION")
        print("="*60)
        eval_main()
    
    if args.mode == 'plot' or args.mode == 'all':
        print("\n" + "="*60)
        print("STEP 3: PLOTTING")
        print("="*60)
        plot_main()


if __name__ == "__main__":
    main()

