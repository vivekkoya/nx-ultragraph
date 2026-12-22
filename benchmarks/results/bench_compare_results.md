# Benchmark Results: Vanilla NetworkX vs. ParallelGraph vs. nx-ultragraph

- **Host**: `Linux-7.0.0-34-generic-x86_64-with-glibc2.39` (`x86_64`), CPUs=`20`, `n_jobs=10`
- **Versions**: Python `3.12.3`, NetworkX `3.7`, nx-parallel `0.4`
- **Peak RSS**: `399.11 MiB`

| Graph | Algorithm | Vanilla NX (ms) | Parallel loky (ms) | Ultra Cold (ms) | Ultra Warm (ms) | Ultra NumPy (ms) | Warm Speedup vs NX |
|---|---|---:|---:|---:|---:|---:|---:|
| ER_DiGraph_V500 | apsp_unweighted | 69.515 | 135.855 | 30.528 | 27.607 | 5.029 | 2.52x |
| ER_DiGraph_V500 | apsp_dijkstra | 411.479 | 99.079 | 41.691 | 38.77 | 4.227 | 10.61x |
| ER_DiGraph_V500 | betweenness_unweighted | 330.143 | 486.609 | 7.072 | 4.152 | None | 79.52x |
| ER_DiGraph_V500 | betweenness_weighted | 864.422 | 135.615 | 11.049 | 8.128 | None | 106.35x |
| BA_Graph_V500 | apsp_unweighted | 62.091 | 430.91 | 24.352 | 21.62 | 4.852 | 2.87x |
| BA_Graph_V500 | apsp_dijkstra | 518.826 | 114.117 | 43.617 | 40.885 | 4.661 | 12.69x |
| BA_Graph_V500 | betweenness_unweighted | 343.854 | 481.847 | 7.042 | 4.31 | None | 79.78x |
| BA_Graph_V500 | betweenness_weighted | 937.382 | 134.076 | 9.575 | 6.843 | None | 136.98x |
| ER_DiGraph_V800 | apsp_unweighted | 211.539 | 454.704 | 69.668 | 65.42 | 6.992 | 3.23x |
| ER_DiGraph_V800 | apsp_dijkstra | 1163.522 | 252.23 | 111.214 | 106.966 | 8.615 | 10.88x |
| ER_DiGraph_V800 | betweenness_unweighted | 1006.633 | 653.287 | 11.102 | 6.853 | None | 146.89x |
| ER_DiGraph_V800 | betweenness_weighted | 2669.538 | 456.907 | 38.837 | 34.588 | None | 77.18x |
| BA_Graph_V800 | apsp_unweighted | 186.492 | 489.46 | 68.556 | 63.17 | 32.748 | 2.95x |
| BA_Graph_V800 | apsp_dijkstra | 1510.299 | 342.007 | 129.046 | 123.659 | 9.676 | 12.21x |
| BA_Graph_V800 | betweenness_unweighted | 1088.722 | 744.451 | 17.425 | 12.039 | None | 90.44x |
| BA_Graph_V800 | betweenness_weighted | 2926.1 | 534.442 | 19.388 | 14.001 | None | 208.99x |
