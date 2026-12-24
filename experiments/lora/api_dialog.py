"""Extra HTTP checks for routing and isolated Redis history, outside the scored questions."""
import argparse
import asyncio
import json
import logging
import secrets
from pathlib import Path
from uuid import uuid4

from pydantic import SecretStr

from app.config import Settings
from app.services.chat import OUT_OF_SCOPE_ANSWER
from scripts.load_test import local_api

from .api_run import MODELS, Observations


async def check(variant, metrics):
    port, model = MODELS[variant]
    keys = [secrets.token_urlsafe(32) for _ in range(2)]
    headers, other = [{"Authorization": f"Bearer {key}"} for key in keys]
    settings = Settings(
        generation_model=model, generation_base_url=f"http://127.0.0.1:{port}",
        chat_api_keys={f"eval-{uuid4().hex}": SecretStr(key) for key in keys},
        chat_history_ttl=180,
    )
    route = "/api/v1/chat"
    result = {"variant": variant, "model": model}
    async with local_api(settings, on_context=metrics.context) as client:
        unauth = await client.post(route, json={"message": "Тест"})
        result["auth_required"] = unauth.status_code == 401
        empty = await client.post(route, headers=headers, json={"message": " "})
        result["empty_rejected"] = empty.status_code == 422
        outside = await client.post(route, headers=headers, json={"message": "Как испечь яблочный пирог?"})
        result["out_of_scope"] = outside.json().get("answer") == OUT_OF_SCOPE_ANSWER
        if outside.json().get("chat_id"):
            deleted = await client.delete(f"{route}/{outside.json()['chat_id']}", headers=headers)
            deleted.raise_for_status()
        first = await client.post(route, headers=headers, json={
            "message": "Какие порты указаны для корпоративного SMTP-шлюза с авторизацией по логину и паролю?",
        })
        result["first_status"] = first.status_code
        if not first.json().get("chat_id"):
            return result
        chat = first.json()["chat_id"]
        url = f"{route}/{chat}"
        try:
            result["first_answer"] = first.json()["answer"]
            result["owner_isolated"] = (await client.get(url, headers=other)).status_code == 404
            payload = {"chat_id": chat, "message_id": str(uuid4()),
                       "message": "А если через него отправить без авторизации, дойдёт ли письмо внешнему получателю?"}
            followup = await client.post(route, headers=headers, json=payload)
            result["followup_status"] = followup.status_code
            result["followup_answer"] = followup.json().get("answer")
            observed = metrics.data[followup.headers["x-request-id"]]
            result["followup_outcome"] = observed.get("outcome")
            result["followup_context"] = observed.get("context", [])
            if followup.status_code == 200:
                replay = await client.post(route, headers=headers, json=payload)
                result["replayed"] = replay.json() == followup.json() and (
                    metrics.data[replay.headers["x-request-id"]].get("outcome") == "replayed"
                )
                history = await client.get(url, headers=headers)
                result["turns"] = len(history.json()["turns"])
        finally:
            deleted = await client.delete(url, headers=headers)
            deleted.raise_for_status()
        result["deleted"] = (await client.get(url, headers=headers)).status_code == 404
    return result


async def main(path):
    metrics = Observations()
    logging.basicConfig(level=logging.INFO, handlers=[metrics])
    path.mkdir(exist_ok=True, parents=True)
    records = [await check(variant, metrics) for variant in MODELS]
    (path / "dialog.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(".local/lora/api-four"))
    asyncio.run(main(parser.parse_args().out))
