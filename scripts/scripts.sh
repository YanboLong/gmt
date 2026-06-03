# 1. Convert CSV to NPZ
python scripts/csv_to_npz.py --input_file ./example/dance1_subject2.csv --input_fps 30 --headless

#  convert PKL to NPZ
python scripts/pkl_to_npz.py --input_file ./example/12_04_poses_processed.pkl --input_fps 30 --headless

# 2. Replay NPZ
python scripts/replay_npz.py --motion_file=./example/mirax3_gmr_qinghaiyao_v3.npz

python scripts/replay_npz.py --motion_file=./example/mirax3_gmr_qinghaiyao_v3.npz --robot=mirax3

# 3. Train RL Policy
python scripts/rsl_rl/train.py --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
--motion_file ./example/dance1_subject2.npz \
--logger tensorboard --run_name g1_dance --num_envs=128
--headless 

python scripts/rsl_rl/train.py --task=Tracking-Flat-MIRAX3-Wo-State-Estimation-v0 \
--motion_file ./example/12_04_poses_processed.npz \
--headless --logger tensorboard --run_name mirax3_taichi
-num_envs=128

python scripts/rsl_rl/train.py --task=Tracking-Flat-MIROX1-Wo-State-Estimation-v0 \
--motion_file ./example/mirox1_run/mirox1_run_3m.npz \
--logger tensorboard --run_name mirox1_run_3m \
--num_envs=4096 --headless

python scripts/rsl_rl/play.py --task=Tracking-Flat-MIROX1-Wo-State-Estimation-v0 \
--motion_file ./example/mirox1_run.npz --load_run 2025-12-05_14-08-10_mirox1_run  --num_envs=2 2025-12-10_21-44-07_mirox1-1_run_3m


python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
--motion_file ./example/dance1_subject2.npz \
--load_run 2025-10-10_16-14-47_g1_dance  --checkpoint model_29500 --num_envs=2

python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-Wo-State-Estimation-v0 \
--motion_file ./example/dance1_subject2.npz \
--load_run 2025-10-10_16-14-47_g1_dance  --checkpoint model_29500 --num_envs=2

python scripts/rsl_rl/play.py --task=Tracking-Flat-MIRAX3-Wo-State-Estimation-v0 \
--motion_file ./example/mirax3_gmr_qinghaiyao_v3.npz \
--load_run 2025-10-23_09-21-57_mirax3_qinghaiyaov3_4096 --checkpoint model_29999 --num_envs=2
# 5. sim2sim
python scripts/sim2sim_g1.py


python scripts/rsl_rl/train.py --task Tracking-Flat-MIRAX2-Wo-State-Estimation-v0 --num_envs 16384 --headless --logger tensorboard --motion_file ./data/mirax2/beyond_npz/ --run_name gmt 

exportGMT_DIST_PHYSICAL_GPUS=4,5,6,7
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/rsl_rl/train.py \
  --task Tracking-Flat-MIRAX2-Wo-State-Estimation-v0 \
  --num_envs 8192 --headless --logger tensorboard --run_name gmt \
  --motion_file data/beyond_npz/ \
  --distributed

python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/rsl_rl/train.py   --task Tracking-Flat-MIRAX2.1-Sonic-v0  \
        --num_envs 4096 --headless --logger tensorboard --run_name gmt \
        --motion_file data/mirax2.1/classification‌_motion_beyond/   --distributed --resume=True --load_run 2026-05-20_17-10-17_gmt

nohup jupyter lab --port=8890 --NotebookApp.token=''  &
