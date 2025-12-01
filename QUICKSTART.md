# Quick Start Guide

This guide will help you get started quickly with the Cart-Pole Balance implementation.

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: If you encounter issues with `dm_control`:

- You may need to install MuJoCo separately
- On Windows: Download from https://mujoco.org/download
- On Linux/Mac: `pip install mujoco`

## Step 2: Test Environment

Verify that the environment can be created:

```bash
python create_env.py
```

This should successfully create and test the cartpole environment.

## Step 3: Run Complete Workflow

Run training, evaluation, and plotting:

```bash
python main.py --mode all
```

This will:

1. Train three models (seeds 0, 1, 2) - **takes 1-3 hours per seed**
2. Evaluate all models (seed 10)
3. Generate learning curve plots

## Step 4: View Results

After completion, you'll find:

- **Models**: `models/sac_cartpole_seed_{0,1,2}.zip`
- **Results**: `results/` directory
- **Plots**: `figures/learning_curve.png`
- **TensorBoard logs**: `logs/` directory

To view training progress in TensorBoard:

```bash
tensorboard --logdir logs
```

## Running Individual Steps

### Train Only

```bash
python train.py
```

### Evaluate Only (requires trained models)

```bash
python evaluate.py
```

### Plot Only (requires results from training/evaluation)

```bash
python plot_results.py
```

## Troubleshooting

### Issue: Environment creation fails

- Try installing `dm2gym`: `pip install dm2gym`
- Ensure MuJoCo is installed
- Check that `dm_control` is properly installed

### Issue: Out of memory

- Reduce `TOTAL_TIMESTEPS` in `config.py`
- Reduce `buffer_size` in hyperparameters

### Issue: Training is slow

- This is normal - 500,000 timesteps takes time
- Consider reducing `TOTAL_TIMESTEPS` for testing
- Use GPU if available (Stable-Baselines3 supports GPU)

## Expected Runtime

- Training per seed: 1-3 hours (CPU)
- Evaluation: ~5 minutes
- Plotting: ~1 minute
- Total: ~3-9 hours for complete workflow

## Configuration

Edit `config.py` to adjust:

- Training timesteps
- Hyperparameters
- Evaluation frequency
- Environment task (balance, balance_sparse, etc.)

## Next Steps

1. Review the generated learning curves
2. Check TensorBoard for detailed training metrics
3. Read `IMPLEMENTATION.md` for detailed explanations
4. Use results for your assignment report
