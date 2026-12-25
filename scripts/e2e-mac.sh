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
type_text() { events "keystroke \"$1\""; }
press() { events "key code $1"; }
start() {
    open --stdout "$out/$1.log" --stderr "$out/$1.log" --env RUST_LOG=info,mac_platform=debug,daemon::controller=debug /Applications/TRFlow.app --args "${@:2}"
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

# Another word: the one just taken back is not offered again.
type_text " topla"
sleep 2
press 126
sleep 1
shot 4-list
press 126
sleep 1
press 124
sleep 1
listed=$(text)
echo "from the list: [$listed]"
case "$listed" in
    "Merhaba nas topla"?*) ;;
    *) echo "FAILED: nothing was taken from the list"; status=1 ;;
esac

# A password field: nothing may be suggested or remembered there.
cat > /tmp/parola.html <<'HTML'
<!doctype html><title>Deneme</title><input id=a style="font-size:30px" autofocus><input id=b type=password style="font-size:30px">
HTML
open -a Safari /tmp/parola.html
sleep 15
type_text "Bugun topla"
sleep 2
shot 5-safari
press 48
type_text "Bugun topla"
sleep 2
shot 6-password
open /Applications/TRFlow.app
sleep 5
shot 7-window
ls -la "$data"
tail -40 "$out/app.log"
exit $status
