# Tmux Cheat Sheet

## Starting and Managing Sessions
- **Start new session:** `tmux`
- **Start new named session:** `tmux new -s session_name`
- **Attach to a session:** `tmux attach -t session_name`
- **List sessions:** `tmux ls`
- **Detach from session:** `Ctrl+b d`

## Windows and Panes
- **Create new window:** `Ctrl+b c`
- **Switch to window:** `Ctrl+b number`
- **Rename current window:** `Ctrl+b ,`
- **Split pane horizontally:** `Ctrl+b %`
- **Split pane vertically:** `Ctrl+b "`
- **Navigate between panes:** `Ctrl+b arrow_key`
- **Resize pane:** `Ctrl+b arrow_key` (after `Ctrl+b :` and `resize-pane`)

## Miscellaneous
- **Scroll mode:** `Ctrl+b [`, then use arrow keys; `q` to exit
- **Capture pane content:** `Ctrl+b :`, then `capture-pane`
- **Save content to a file:** `Ctrl+b :`, then `save-buffer filename`
- **Show tmux options:** `Ctrl+b ?`
