# Server tests (CPU only). serve_scheduler: the scheduler with a multi-token-per-round generator.
# serve_server: the HTTP API end to end against FakeGenerator (needs the tokenizer and chat template of
# OBLINFER_MODEL_DIR, skipped otherwise).
oblinfer_add_test(NAME serve_scheduler SOURCES test_scheduler.cpp LIBS oblinfer_engine LABELS serve TIMEOUT 60)
oblinfer_add_test(NAME serve_server SOURCES test_server.cpp LIBS oblinfer_serve LABELS serve TIMEOUT 300)
