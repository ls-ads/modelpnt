#!/bin/sh
# Every `uses:` in the given workflow files must name a local action or a
# full commit SHA: the 40 hex characters right after the action's @, then
# the reference's end (a quote, a space, a comment or the line's end). A
# SHA anywhere else on the line, such as in a comment, does not count.
# Files that do not exist (an unmatched glob) are passed over.
# Exits 1, listing the lines, if any is not pinned.
status=0
for file in "$@"; do
    [ -f "$file" ] || continue
    unpinned=$(grep -nE '^[[:space:]]*-?[[:space:]]*uses:' "$file" |
        grep -vE "uses:[[:space:]]*['\"]?\./|uses:[[:space:]]*['\"]?[^@[:space:]'\"#]+@[0-9a-f]{40}(['\"#[:space:]]|\$)")
    if [ -n "$unpinned" ]; then
        echo "Not pinned to a full commit SHA in $file:"
        echo "$unpinned"
        status=1
    fi
done
exit $status
