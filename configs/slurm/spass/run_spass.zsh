#!/usr/bin/env zsh

# Run each script only after the previous one finished OK.
# If you want to continue even on failure, change afterok -> afterany.

scripts=(amae_base.sh asit_base.sh eat_base.sh beats_base.sh sslam_base.sh)

prev=""
for s in $scripts; do
  if [[ -z $prev ]]; then
    prev=$(sbatch --parsable "$s")
  else
    prev=$(sbatch --parsable --dependency=afterany:$prev "$s")
  fi
  print "submitted $s as job $prev"
done