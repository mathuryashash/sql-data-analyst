from env.server import app as _app
import uvicorn


def main():
    uvicorn.run(_app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()

__all__ = ["app", "main"]
