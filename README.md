# EEE5716_Final_Project_G7
ML modeling attacks on arbiter-based PUFs (EEE4714 Fall 2026, Project 2, Group 7)

The course data files go in data/ (not included in this repo).

part_b_k6.py  (Kyle Jeter)
  Graduate extension: Part B attack on the 6-XOR PUF (xor_k6_train.npz).
  Needs part_b.py and load_crps.py in the same folder.
  Run:    python part_b_k6.py            final model only (~6 min on 2 cores)
          python part_b_k6.py --curve    also runs the 200k/500k/1M learning curve
  Writes: predictions/pred_xor_k6.txt, results/weights_xor_k6.npy,
          results/part_b_k6_curve.csv, part_b_k6_final.csv, part_b_k6_restarts.csv

part_b_repeated.py  (Kyle Jeter)
  Graduate extension: repeated-measurement 4-XOR PUF (xor_k4_repeated.npz).
  Compares training on one measurement vs. the majority vote of 15.
  Needs part_b.py and load_crps.py in the same folder.
  Run:    python part_b_repeated.py
  Writes: predictions/pred_xor_k4_repeated.txt, results/weights_xor_k4_repeated.npy,
          images/PartB_Repeated.png, results/part_b_repeated_curve.csv,
          part_b_repeated_final.csv, part_b_repeated_summary.csv