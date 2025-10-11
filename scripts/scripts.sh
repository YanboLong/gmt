# 1. Convert CSV to NPZ
python scripts/csv_to_npz.py --input_file ./example/dance1_subject2.csv --input_fps 30 --headless

# 2. Replay NPZ
 python scripts/replay_npz.py --motion_file=./example/dance1_subject2.npz

# 3. Train RL Policy
python scripts/rsl_rl/train.py --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
--motion_file ./example/dance1_subject2.npz \
--headless --logger tensorboard --run_name g1_dance

python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
--motion_file ./example/dance1_subject2.npz \
--load_run 2025-10-10_16-14-47_g1_dance  --checkpoint model_29500 --num_envs=2 

# 5. sim2sim
python scripts/sim2sim_g1.py