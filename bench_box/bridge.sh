for a in '{"label": "full", "parts": 4}' '{"label": "parts1", "parts": 1}' '{"label": "bins10", "parts": 1, "n_bins": 10}' '{"label": "f32", "parts": 1, "n_bins": 10, "x64": false, "dtype": "float32"}' '{"label": "national", "parts": 1, "n_bins": 10, "x64": false, "dtype": "float32", "hold": true}'; do
  uv run --no-sync --with "zarr>=3" python -I bench_box/bridge.py "$a" 2>&1 | grep -E '^\{|Error' | tail -1
done
