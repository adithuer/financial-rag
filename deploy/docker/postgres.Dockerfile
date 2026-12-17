# Postgres with pgvector and pg_textsearch (BM25), for Compose and the
# integration tests (tests/integration/conftest.py).

# 0.8.7, not 0.8.6: the pg_textsearch package needs Postgres 18.7 or newer.
FROM pgvector/pgvector:0.8.7-pg18-trixie

# From the PostgreSQL apt repository that the base image already uses; pinned
# like the base image. Debian's fixes since the base image was built come
# first, without Postgres's own packages, so their versions stay as pinned.
# gosu, which only switches from root to postgres, isn't needed.
RUN apt-get update \
    && apt-mark hold 'postgresql-*' \
    && apt-get upgrade -y \
    && apt-mark unhold 'postgresql-*' \
    && apt-get install -y --no-install-recommends \
       postgresql-18-pg-textsearch=1.6.0+dfsg-2.pgdg13+1 \
    && rm -rf /var/lib/apt/lists/* /usr/local/bin/gosu

# Never root: a mounted data folder must already belong to postgres (uid 999).
USER postgres

# pg_textsearch must be loaded when the server starts. Set on every start, not
# in postgresql.conf: the sample config only reaches new data folders, so an
# existing volume would start without it.
CMD ["postgres", "-c", "shared_preload_libraries=pg_textsearch"]
