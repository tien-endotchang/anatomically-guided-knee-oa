#!/usr/bin/env bash
# Exercise the public path without a study configuration, split or radiograph.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
unset KNEEOA_SPLIT_DIR KNEEOA_OAI_H5 KNEEOA_MOST_H5 KNEEOA_RUNS
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 MPLBACKEND=Agg
for action in numbers tables matrices figures all verify
do
  bash command_publication.sh "$action" --help >/dev/null
done
python3 -B -m unittest discover -s tests -p 'test_publication*.py' -v
