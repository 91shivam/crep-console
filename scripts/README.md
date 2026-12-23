# CReP Runnable Python Scripts (§10.1–10.8)

Clean standalone implementations reconstructed from Section 10 of the Semester IV final report.

| Script | Report Section | Table | Dependencies |
| --- | --- | --- | --- |
| `crep_10_1_grid.py` | §10.1 Grid channel, calibration, noise sweep | Table 2 | stdlib |
| `crep_10_2_checksums.py` | §10.2 Parity vs directional checksum & collisions | Table 3 | stdlib |
| `crep_10_3_cost_aware.py` | §10.3 Finite-horizon backward induction (`theory_policy`) | Table 4 | stdlib |
| `crep_10_4_return_loss.py` | §10.4 Return-channel loss & `mismatch_cap3` | Table 5 | stdlib |
| `crep_10_5_guided_joint.py` | §10.5 Guided joint sender-receiver (REINFORCE + Gumbel-softmax) | Table 6 | `torch` |
| `crep_10_6_transfer.py` | §10.6 Grid size & 5-goal transfer (`collision_counts`) | Table 8 | stdlib |
| `crep_10_7_mpe2_overlay.py` | §10.7 MPE2 `simple_speaker_listener_v4` custom overlay | Table 9 | `numpy`, `mpe2` |
| `crep_10_8_loss_trained.py` | §10.8 Loss-trained guided joint sender-receiver | Table 7 | `torch` |

## Run in WSL (`Ubuntu-24.04`)

```bash
cd /mnt/d/Crep_project/scripts
python3 crep_10_1_grid.py
python3 crep_10_2_checksums.py
python3 crep_10_3_cost_aware.py
python3 crep_10_4_return_loss.py
python3 crep_10_6_transfer.py
```

For the optional PyTorch / MPE2 scripts:

```bash
pip install torch mpe2
python3 crep_10_5_guided_joint.py
python3 crep_10_8_loss_trained.py --train-loss 0.5
python3 crep_10_7_mpe2_overlay.py
```
