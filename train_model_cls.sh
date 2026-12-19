#!/usr/bin/env bash
set -eu

# Presets for the three classification experiments. Pass extra Train.py flags last.
case "${1:-}" in
    1) preset=(--xmnet) ;;
    2) preset=(--xmnet --maskguided) ;;
    3) preset=() ;;
    *) echo "Usage: $0 {1|2|3} [backbone] [data_dir] [extra Train.py options]" >&2
       exit 2 ;;
esac
backbone=${2:-densenet161}
data_dir=${3:-./data}
exec python -u "$(dirname "$0")/Train.py" --cls_included "${preset[@]}" \
    --backbone_class "$backbone" --data_dir "$data_dir" --dataset soybean_2_1 "${@:4}"
