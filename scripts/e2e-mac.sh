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

# Nothing here may wait for an answer to a question nobody sees.
limit() { perl -e 'alarm shift; exec @ARGV' "$@"; }
events() { limit 20 osascript -e "tell application \"System Events\" to $1"; }
shot() { limit 20 screencapture -x "$out/$1.png" || true; }
text() { events 'get value of text area 1 of scroll area 1 of window 1 of process "TextEdit"'; }
# At the pace of a person.
type_text() {
    limit 30 osascript -e "repeat with c in characters of \"$1\"" -e 'tell application "System Events" to keystroke (c as text)' -e 'delay 0.09' -e 'end repeat'
}
press() { events "key code $1"; }
start() {
    open --stdout "$out/$1.log" --stderr "$out/$1.log" --env NO_COLOR=1 --env RUST_LOG=info,mac_platform=debug,daemon::controller=debug /Applications/TRFlow.app --args "${@:2}"
}
quit() { pkill -TERM -x TRFlow; sleep 2; }

cp -R "$app" /Applications/

# Without the permission: the window opens and shows the card.
mkdir -p "$data"
echo '{"onboarding_dismissed": true}' > "$data/settings.json"
start first
sleep 10
shot 1-without-permission
grep -q "Waiting for the Accessibility permission" "$out/first.log" || echo "note: the permission was there already"

for db in "/Library/Application Support/com.apple.TCC/TCC.db" "$HOME/Library/Application Support/com.apple.TCC/TCC.db"; do
    sudo sqlite3 "$db" "INSERT OR REPLACE INTO access (service, client, client_type, auth_value, auth_reason, auth_version, indirect_object_identifier, flags) VALUES ('kTCCServiceAccessibility', 'dev.trflow.TRFlow', 0, 2, 3, 1, 'UNUSED', 0);" || true
done
# In the settings macOS tells the program at once. Written into the database, it only counts after a
# restart of the service, and a running program may not hear of it.
sudo killall tccd; killall tccd
sleep 6
status=0
grep -q "Keyboard is being read" "$out/first.log" || echo "note: the running program did not notice the permission"
quit

start app --minimized
sleep 6
open -a TextEdit
sleep 3
events 'keystroke "n" using command down'
sleep 2

type_text "Merhaba nas"
sleep 2
shot 2-suggestion
before=$(text)
press 126
sleep 1
shot 3-list
press 126
sleep 1
press 124
sleep 2
listed=$(text)
echo "from the list: [$listed]"
case "$listed" in
    "$before"?*) ;;
    *) echo "FAILED: nothing was taken from the list"; status=1 ;;
esac

events 'keystroke "n" using command down'
sleep 2
type_text "Merhaba nas"
sleep 2
press 124
sleep 2
after=$(text)
shot 4-accepted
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

# A new start, which does not know that the word was taken back.
quit
rm -f "$data/style_profile.redb"
start web --minimized
sleep 5

# A password field: nothing may be suggested or remembered there.
cat > /tmp/deneme.html <<'HTML'
<!doctype html><title>Deneme</title><input id=a style="font-size:30px" autofocus><input id=b type=password style="font-size:30px"><p id=c contenteditable style="font:24px Georgia;border:1px solid">.</p>
HTML
open -a Safari /tmp/deneme.html
sleep 15
type_text "Merhaba nas"
sleep 2
shot 5-safari
grep "caret=" "$out/web.log" | tail -1
grep -q "caret=Some" "$out/web.log" || { echo "FAILED: no caret in Safari"; status=1; }
press 124
sleep 2
shot 6-safari-accepted
press 48
sleep 1
seen=$(grep -c "caret=" "$out/web.log")
type_text "Merhaba nas"
sleep 2
shot 7-password
test "$seen" = "$(grep -c "caret=" "$out/web.log")" || { echo "FAILED: the caret was looked for in a password field"; status=1; }
press 48
sleep 1
press 119
type_text " Merhaba nas"
sleep 2
shot 8-editor
open /Applications/TRFlow.app
sleep 5
shot 9-window
ls -la "$data"
tail -60 "$out/web.log"
exit $status
