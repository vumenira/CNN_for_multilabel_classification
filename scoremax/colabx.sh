#!/bin/bash
acct="$1"; shift
PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
lock=/tmp/colabx.lock
tries=0; while ! mkdir "$lock" 2>/dev/null; do sleep 0.3; tries=$((tries+1)); if [ $tries -gt 60 ]; then rmdir "$lock" 2>/dev/null; fi; done
"$PY" -c "import keyring,sys; s='google-colab-cli'; keyring.set_password(s,'oauth_token', keyring.get_password(s,'oauth_token_'+sys.argv[1]))" "$acct"
( sleep 8; rmdir "$lock" 2>/dev/null ) &
exec "$HOME/.local/bin/colab" --config "$HOME/.config/colab-cli/sessions_$acct.json" "$@"
