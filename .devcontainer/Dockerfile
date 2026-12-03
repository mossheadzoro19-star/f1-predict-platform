FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

# The base image includes a Yarn APT source whose signing key is unavailable.
# Remove that unrelated source before Dev Container Features run apt-get update.
RUN rm -f /etc/apt/sources.list.d/yarn.list /etc/apt/sources.list.d/yarn.sources \
    && if [ -f /etc/apt/sources.list ]; then \
         sed -i '\|dl.yarnpkg.com|d' /etc/apt/sources.list; \
       fi \
    && find /etc/apt/sources.list.d -type f \( -name '*.list' -o -name '*.sources' \) \
         -exec sh -c 'grep -qi "dl.yarnpkg.com" "$1" && rm -f "$1" || true' _ {} \;
