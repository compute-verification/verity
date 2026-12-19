#!/usr/bin/env bash
# The serving benchmark's node session, which moved to benchmarks/next/serving/session.sh; its inputs are that script's.
exec bash benchmarks/next/serving/session.sh "$@"
