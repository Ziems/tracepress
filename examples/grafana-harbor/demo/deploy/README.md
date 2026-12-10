# A public, watch-only live eval

The Terminal-Bench race from `monitor.py`, played on a loop on one small server, for anyone with
the link to watch. Visitors get Grafana as anonymous viewers: no login, nothing to edit, no
Explore. Only Grafana is public, through Caddy (HTTPS from Let's Encrypt); Loki and the OTLP intake
have no public port, so nobody can send results in.

The race is computed once, where there's CPU to spare, and recorded: `demo/record.py` saves every
write to Grafana with its timing. The server only plays that back with `demo/play.py`, which takes
almost no CPU, no trial data and no API key. Each loop recreates the backend (a clean Loki), plays
the race (about 40 minutes) and holds the final results on screen (`HOLD`, 7 minutes by default).

## Record a race

```bash
cd ../..                                                            # examples/grafana-harbor
uv run python demo/record.py <trials> --warm                       # once: fills the LM cache
uv run python demo/record.py <trials> race.pkl.gz                  # the race at 12x, about 40 minutes
```

To save time, record at `--speed 60` (about 8 minutes) and set `SLOWER=5` in `.env`: the
server then stretches its timing back to 12x.

## Run the server

It needs Docker with the compose plugin, ports 80 and 443 open, about 2 GB of memory, this
repository at `/srv/tracepress/repo` (the systemd unit assumes it), the recording, and a DNS A
record for the site's name pointing at it before the first start (Caddy gets its certificate then).

```bash
cp .env.example .env            # fill in the name, an admin password and the recording's path
docker compose build replay
sudo cp tracepress-demo.service /etc/systemd/system/
sudo systemctl enable --now tracepress-demo
```

`journalctl -u tracepress-demo -f` shows the races. The admin login is at `/login` (user `admin`).
To change the race, record a new one and replace the file: the next loop plays it.

## Try it locally

With `SITE_ADDRESS=:80`, `HTTP_PORT=8080` and `PUBLIC_URL=http://localhost:8080` in `.env`, run
`./loop.sh` and open http://localhost:8080.
