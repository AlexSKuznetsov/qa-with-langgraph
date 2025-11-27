import os

import logfire

logfire.configure(
    send_to_logfire="if-token-present",
    service_name=os.getenv("LOGFIRE_SERVICE_NAME", "assistant-cli"),
    environment=os.getenv("LOGFIRE_ENVIRONMENT", "local"),
)

from assistant.cli import main


if __name__ == "__main__":
    main()
