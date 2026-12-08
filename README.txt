Project 2: Machine learning modeling attacks on arbiter-based PUFs
Read Section 2 of Project_Descriptions_F26.pdf first.

Contents
  data/CRPSets.csv, data/CRPSets.xls   12000 CRPs of a 64-stage arbiter PUF (columns 1-64 challenge, 65 response)
  data/xor_k2_train.npz ... xor_k6_train.npz
                                       k-XOR arbiter PUFs, 64 stages, noisy training CRPs
                                       (100k, 200k, 500k, 1M and 2M CRPs)
  data/ipuf_1_4_train.npz              (1,4) interpose PUF, 1M CRPs (graduate option)
  data/xor_k4_repeated.npz             100k challenges of a 4-XOR PUF, each measured 15 times;
                                       "ones" = number of measurements that returned 1 (graduate option)
  data/*_test_challenges.npz           10000 hidden-test challenges per set (no responses)
  load_crps.py                         loaders and save_predictions()
  puf_sim.py                           NumPy simulator of arbiter, XOR arbiter and interpose PUFs
                                       (for your own experiments; the datasets used secret seeds)

Quick start
  python load_crps.py        prints a summary of every dataset

  from load_crps import load_train, load_test_challenges, save_predictions
  C, r = load_train("data/xor_k3_train.npz")      # C: (N, 64) 0/1 challenges, r: (N,) 0/1 responses
  Ct = load_test_challenges("data/xor_k3_test_challenges.npz")
  save_predictions(my_predictions, "predictions/pred_xor_k3.txt")

Prediction files
  One file per set, named pred_<set>.txt, 10000 lines of 0 or 1 in test-challenge order.
  Set names: xor_k2, xor_k3, xor_k4, xor_k5, xor_k6, ipuf_1_4, xor_k4_repeated.
  The TAs score them against stable (majority-of-101-measurements) responses.

Conventions (see puf_sim.py)
  bit i of a challenge drives stage i (column 1 of CRPSets is stage 0);
  response 1 means the (XORed) delay difference is negative.
