# Source this file after the Kimi runtime environment and final PYTHONPATH setup.
# It exposes the native package; selecting an EP dispatcher remains explicit.
export KIMI_UDMA_EXTENSION_ROOT="${KIMI_UDMA_EXTENSION_ROOT:-/mnt/share/g00815994/kimi-k31/runtime-multinode/udma-extension-0.4.0/python}"
if [[ ! -f "$KIMI_UDMA_EXTENSION_ROOT/ops_transformer_catccos_udma/_C.abi3.so" ]]; then
    echo "Missing pinned UDMA package: $KIMI_UDMA_EXTENSION_ROOT" >&2
    return 1
fi
case ":${PYTHONPATH:-}:" in
    *":$KIMI_UDMA_EXTENSION_ROOT:"*) ;;
    *) export PYTHONPATH="$KIMI_UDMA_EXTENSION_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
