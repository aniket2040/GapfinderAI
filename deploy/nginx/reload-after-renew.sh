#!/usr/bin/env bash
# Certbot deploy hook: validate the Nginx configuration, then reload Nginx so
# the renewed certificate is served. Certbot runs it only after a successful renewal.
#
# Install as: /etc/letsencrypt/renewal-hooks/deploy/reload-after-renew.sh (mode 755, root-owned)
# If `nginx -t` fails, `set -e` aborts before the reload and the running
# Nginx keeps serving with its previous configuration.
set -euo pipefail

nginx -t
systemctl reload nginx
