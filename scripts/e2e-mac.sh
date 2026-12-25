#!/bin/bash
# Types into TextEdit with the packaged program running, accepts a suggestion and checks the text.
# Changes the permissions of the Mac it runs on, so it only runs on GitHub's throwaway machines.
# Usage: scripts/e2e-mac.sh <folder for pictures>
set -uo pipefail
cd "$(dirname "$0")/.."
test "${GITHUB_ACTIONS:-}" = true || { echo "only for GitHub Actions"; exit 2; }
out=$1
mkdir -p "$out"
app=target/package-mac/TRFlow.app
data="$HOME/Library/Application Support/TRFlow"

shot() { screencapture -x "$out/$1.png" || true; }
text() { osascript -e 'tell application "TextEdit" to get text of document 1'; }
type_text() { osascript -e "tell application \"System Events\" to keystroke \"$1\""; }
press() { osascript -e "tell application \"System Events\" to key code $1"; }

# Without the permission: the window opens and shows the card.
RUST_LOG=info "$app/Contents/MacOS/TRFlow" > "$out/first.log" 2>&1 &
sleep 12
shot 1-without-permission
kill %1; wait %1 2>/dev/null

for db in "/Library/Application Support/com.apple.TCC/TCC.db" "$HOME/Library/Application Support/com.apple.TCC/TCC.db"; do
    sudo sqlite3 "$db" "INSERT OR REPLACE INTO access (service, client, client_type, auth_value, auth_reason, auth_version, indirect_object_identifier, flags) VALUES ('kTCCServiceAccessibility', 'dev.trflow.TRFlow', 0, 2, 3, 1, 'UNUSED', 0);" || true
done

cp -R "$app" /Applications/
open --stdout "$out/app.log" --stderr "$out/app.log" --env RUST_LOG=info /Applications/TRFlow.app --args --minimized
sleep 8
open -a TextEdit
sleep 3
osascript -e 'tell application "TextEdit" to make new document' -e 'tell application "TextEdit" to activate'
sleep 2

status=0
type_text "Merhaba nas"
sleep 2
shot 2-suggestion
before=$(text)
press 124
sleep 2
after=$(text)
shot 3-accepted
echo "before: [$before]  after: [$after]"
case "$after" in
    "$before"?*) ;;
    *) echo "FAILED: the suggestion was not typed"; status=1 ;;
esac

# Backspace right after accepting takes the whole word back.
press 51
sleep 2
undone=$(text)
echo "undone: [$undone]"
test "$undone" = "$before" || { echo "FAILED: the word was not taken back"; status=1; }

type_text "l"
sleep 1
press 126
sleep 1
shot 4-list
press 53
open /Applications/TRFlow.app
sleep 5
shot 5-window
ls -la "$data"
tail -40 "$out/app.log"
exit $status
