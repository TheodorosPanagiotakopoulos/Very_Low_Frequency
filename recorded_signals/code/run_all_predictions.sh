#!/bin/bash
# Every LWPC prediction run of the extended test, in the order used.
# Needs LWPC 2.1 (set LWPC_BIN and LWPC_LIB) and the files written by prepare_days.py and invert_days.py.
set -e
cd "$(dirname "$0")"
O="$(cd .. && pwd)/out"
RUN="python3"
$RUN run_grid2.py NAA PA
LAWS="$O/law_published.json $O/law_AO_20170801.json $O/law_AO_20170802.json $O/law_AO_20170803.json"
for tag in AO_20170801 AO_20170802 AO_20170803; do
  $RUN run_chi3.py $tag NAA time $LAWS
  $RUN run_chi3.py $tag NML sign $LAWS
  $RUN run_chi3.py $tag NPM sign $LAWS
done
for tx in NAA NML NPM; do $RUN run_chi3.py PA_20170803 $tx sign $LAWS; done
# other assumed midday profiles
$RUN make_anchor_laws.py
for tag in AO_20170801 AO_20170802 AO_20170803; do
  A="$O/law_${tag}_ancha.json $O/law_${tag}_anchb.json $O/law_${tag}_anchc.json $O/law_${tag}_anchd.json"
  $RUN run_chi3.py $tag NML sign $A
  $RUN run_chi3.py $tag NPM sign $A
done
A="$O/law_AO_20170803_ancha.json $O/law_AO_20170803_anchb.json $O/law_AO_20170803_anchc.json $O/law_AO_20170803_anchd.json"
for tx in NAA NML NPM; do $RUN run_chi3.py PA_20170803 $tx sign $A; done
# the default day model of LWPC on every path
$RUN check_default.py PA_20170803 AO_20170801 AO_20170802 AO_20170803
