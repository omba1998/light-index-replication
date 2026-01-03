# light-index-replication

The goal of this project is to replicate the Dow Jones Industrial Average
using a small subset of its constituent stocks. The selected stocks are
chosen through linear and integer optimization techniques.

The methodology is based on Section 12.3 of the first edition of
Cornuéjols and Tütüncü (2007), "Optimization Methods in Finance".
The project implements both an exact mixed-integer programming approach
and a heuristic Lagrangian-based approach, and evaluates their
out-of-sample performance.
