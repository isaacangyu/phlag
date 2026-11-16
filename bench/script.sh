# benchmark -w 100-25k --pareto --resummarize
# benchmark -w 100-25k --pareto --all-null --resummarize
# benchmark -w 5k 10k 15k 20k --pareto em
# benchmark -w 5k 10k 15k 20k --pareto transition
# benchmark -w 5k 10k 15k 20k --pareto hmm
# benchmark -w 5k 10k 15k 20k --bootstrap 0.05

benchmark -w 5k 10k 15k 20k --null-chunks n8n11n9n2n4n7n1n12n10n5n6n3
benchmark -w 5k 10k 15k 20k --null-chunks n2n10n8n9n11n6n7n4n3n12n1n5
benchmark -w 5k 10k 15k 20k --ap repulsion --lam 1e-4 1e-3 1e-2 0.1 1 5 -b --annealing