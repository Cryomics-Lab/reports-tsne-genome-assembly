# The five-genome circle animation (report figure "fig-anim") and its settling statistics.
fastsne_cpu -i shreds/mix5_L10000_k5.tsv -o anim/mix5_circle.tsv --circle auto --threads 8 \
  --trace anim/mix5_circle.trace --trace-every 5
python3 anim_circle.py anim/mix5_circle.tsv anim/mix5_circle.trace lengths.tsv anim/mix5_circle.mp4 --gif anim/mix5_circle.gif
python3 trace_stats.py anim/mix5_circle.tsv anim/mix5_circle.trace lengths.tsv --len 10000 --step 1000 \
  > results/trace_stats_mix5_circle.tsv
