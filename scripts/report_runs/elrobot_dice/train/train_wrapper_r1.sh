#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Wrapper for the ${SERVER} seed-1 replicate training (teammate 12-10): runs train_dice.sh exactly as given, then releases GPU_LOCK only if it still holds
# this run's line. usage (from scripts/cutting/policy, env LEROBOT_BIN OUT_ROOT POLICY_DEVICE SAVE_FREQ set): train_seed1_wrapper_r1.sh <lock file> <lock line> <train_dice.sh args...>
set -u
LOCK=$1; LINE=$2; shift 2
bash train_dice.sh "$@"; rc=$?
if [ "$(cat "$LOCK" 2>/dev/null)" = "$LINE" ]; then rm -f -- "$LOCK"; echo "lock released after rc=$rc $(date +%F_%T)"; else echo "lock not ours (or gone): left as is; rc=$rc $(date +%F_%T)"; fi
exit $rc
