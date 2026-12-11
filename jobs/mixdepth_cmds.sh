# Five genomes mixed, each at its own depth (5 kb median reads, 5-mers), with and without 5% substitutions,
# mapped in 2D with --diag (the mixed-depth series of the "Reading coverage off a map" section).
T=tools/shred_tnf.py   # in fastsne
set -- GCF_000020225.1:30 GCF_000020665.1:3 GCF_000020785.1:15 GCF_000020945.1:50 GCF_000246985.2:7
for e in 0 0.05; do
  for gc in "$@"; do g=${gc%:*}; c=${gc#*:}
    python3 $T --len 5000 --cov $c --k 5 --error $e --seed $c genomes/${g}_genomic.fna.gz > shreds/mixdepth_e${e}_$g.tsv
  done
  (head -1 shreds/mixdepth_e${e}_GCF_000020225.1.tsv; for f in shreds/mixdepth_e${e}_GCF_*.tsv; do tail -n +2 $f; done) > shreds/mixdepth_e$e.tsv
  fastsne_cpu -i shreds/mixdepth_e$e.tsv -o runs/d2_mixdepth_e$e.tsv --threads 8 --diag diag/mixdepth_e$e.tsv
done
