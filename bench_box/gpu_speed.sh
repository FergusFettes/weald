for a in '{}' '{"n_bins": 10}' '{"dtype": "float32"}' '{"n_bins": 10, "dtype": "float32"}' '{"n_bins": 10, "dtype": "float32", "dispersal": "two_dt"}' '{"n": 100}' '{"n": 200}' '{"n": 200, "n_bins": 10, "dtype": "float32"}' '{"n": 400, "n_bins": 10, "dtype": "float32"}'; do
  uv run --no-sync python -I bench_box/probe_speed.py "$a" 2>&1 | tail -1
done
