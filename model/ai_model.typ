Let $R$ be the set of ranks, $P = abs(R)$, and $K$ the set of communication paths (same socket, different socket, or different node). Assume ranks enter each phase together, phases complete in order with no overlap, and path costs within a rank add. Each phase time is set by its slowest rank.

For rank $r in R$, define $S^p_r, S^u_r$ as the number of pack and unpack segments, and $B^p_r, B^u_r$ as their bytes. For each path $k in K$, let $M_{r,k}$ be the number of messages and $V_{r,k}$ the bytes sent by rank $r$.

The total redistribution time is

$ T = T_p + T_e + T_u. $

Pack and unpack are modeled as local copy costs:

$ T_p = max_(r in R) (a_p S^p_r + B^p_r / G_p(P, B^p_r)), $

$ T_u = max_(r in R) (a_u S^u_r + B^u_r / G_u(P, B^u_r)). $

Exchange is modeled by message latency and byte-transfer time:

$ T_e = max_(r in R) (a_m + sum_(k in K) (a_k M_{r,k} + V_{r,k} / G_k(P, V_{r,k}))). $

$a_p, a_u$ are seconds per copy segment; $G_p, G_u$ are effective bytes per second for local copies. $a_m$ is the exchange startup cost in seconds; $a_k$ is seconds per message on path $k$; $G_k$ is effective bytes per second on path $k$. The rates may depend on rank count $P$ and transfer size because ranks contend for memory and links. All parameters are measured for a specified CPU, memory system, MPI implementation, and network.

The layout transition supplies the per-rank segment, byte, and message counts. Root, slab, pencil, and block redistributions differ through those counts and path assignments; the maximum includes any root or other rank bottleneck. Given these inputs and calibrated parameters, the equations predict $T_p$, $T_e$, $T_u$, and total redistribution time $T$.

The same equations apply to different CPUs and node counts by calibrating parameters for each machine and path. Current results validate only one-node Broadwell runs; multi-node and cross-CPU accuracy remains untested.
