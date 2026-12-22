# verl documentations

## Ascend images

The SGLang 1.0.0 images support Ascend A3 and A5 (950) only.
On A2 (910B), use `latest-vllm-910b-ubuntu` or, if you need SGLang, the
[verl v0.9.1 release image](../docker/ascend/supported_tags.md#verl-release-images) with SGLang 0.5.10.

## Build the docs

```bash
# If you want to view auto-generated API docstring, please make sure verl is available in python path. For instance, install verl via:
# pip install .. -e[test]

# Install dependencies needed for building docs.
pip install -r requirements-docs.txt

# Build the docs.
make clean
make html
```

## Open the docs with your browser

```bash
python -m http.server -d _build/html/
```
Launch your browser and navigate to http://localhost:8000 to view the documentation. Alternatively you could drag the file `_build/html/index.html` to your local browser and view directly.
