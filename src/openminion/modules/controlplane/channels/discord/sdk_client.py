"""Optional discord.py Gateway client running its own loop in a thread."""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import Any

from openminion.modules.controlplane.channels.discord.client import (
    DiscordStartupError,
    MissingDiscordDependencyError,
)
from openminion.modules.controlplane.channels.discord.delivery import (
    DiscordTransportError,
)


def _interaction_event(interaction: Any) -> dict[str, Any]:
    return {
        "t": "INTERACTION_CREATE",
        "d": {
            "id": str(interaction.id),
            "token": str(interaction.token),
            "type": int(interaction.type),
            "channel_id": str(interaction.channel_id or ""),
            "guild_id": str(interaction.guild_id or ""),
            "member": {"user": {"id": str(interaction.user.id)}},
            "data": dict(interaction.data or {}),
        },
    }


class DiscordSdkClient:
    def __init__(
        self,
        *,
        token: str,
        application_id: str = "",
        request_members: bool = False,
        guild_ids: tuple[str, ...] = (),
    ) -> None:
        try:
            import discord
        except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
            raise MissingDiscordDependencyError(
                "Discord Gateway requires openminion[discord]."
            ) from exc
        intents = discord.Intents.default()
        intents.message_content = True
        if request_members:
            intents.members = True
        self._discord = discord
        self._client = discord.Client(intents=intents, application_id=None)
        self._guild_ids = guild_ids
        self._tree = discord.app_commands.CommandTree(self._client)
        self._register_commands(discord)
        self._token = token
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._loop = asyncio.new_event_loop()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._bot_user_id: str | None = None
        self._connected = False
        self._connection_error: str | None = None
        self._startup_error: str | None = None
        self._interactions: dict[str, Any] = {}

        @self._client.event  # type: ignore[untyped-decorator]
        async def on_ready() -> None:
            self._connected = True
            self._bot_user_id = str(self._client.user.id) if self._client.user else None
            try:
                for guild_id in self._guild_ids:
                    guild = discord.Object(id=int(guild_id))
                    self._tree.add_command(self._group, guild=guild)
                    await self._tree.sync(guild=guild)
            except (OSError, RuntimeError, ValueError) as exc:
                self._startup_error = f"slash command registration failed: {exc}"
                self._connected = False
            self._ready.set()

        @self._client.event  # type: ignore[untyped-decorator]
        async def on_interaction(interaction: Any) -> None:
            self._interactions[str(interaction.id)] = interaction
            self._queue.put(_interaction_event(interaction))

        @self._client.event  # type: ignore[untyped-decorator]
        async def on_message(message: Any) -> None:
            if self._client.user is not None and message.author == self._client.user:
                return
            self._queue.put(
                {
                    "t": "MESSAGE_CREATE",
                    "d": {
                        "id": str(message.id),
                        "channel_id": str(message.channel.id),
                        "guild_id": str(message.guild.id) if message.guild else None,
                        "author": {
                            "id": str(message.author.id),
                            "bot": bool(message.author.bot),
                        },
                        "content": str(message.content or ""),
                        "attachments": [
                            {
                                "id": str(item.id),
                                "filename": item.filename,
                                "content_type": item.content_type or "",
                                "size": item.size,
                                "url": item.url,
                            }
                            for item in message.attachments
                        ],
                        "referenced_message": (
                            {"id": str(message.reference.message_id)}
                            if message.reference and message.reference.message_id
                            else None
                        ),
                    },
                }
            )

    def _register_commands(self, discord: Any) -> None:
        group = discord.app_commands.Group(
            name="openminion", description="OpenMinion session control"
        )

        async def _pair(interaction: Any, code: str) -> None:
            del interaction, code

        async def _noop(interaction: Any) -> None:
            del interaction

        group.add_command(
            discord.app_commands.Command(
                name="pair", description="Pair this Discord account", callback=_pair
            )
        )
        for name, description in (
            ("status", "Show connection status"),
            ("new", "Start a new session"),
            ("stop", "Stop the active profile"),
            ("help", "Show commands"),
        ):
            group.add_command(
                discord.app_commands.Command(
                    name=name, description=description, callback=_noop
                )
            )
        self._group = group

    @property
    def message_content_intent(self) -> bool:
        return bool(self._client.intents.message_content)

    @property
    def bot_user_id(self) -> str | None:
        return self._bot_user_id

    @property
    def guild_count(self) -> int:
        return len(getattr(self._client, "guilds", []) or [])

    @property
    def latency_ms(self) -> float | None:
        latency = getattr(self._client, "latency", None)
        return float(latency * 1000) if latency is not None else None

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    def connect(self) -> None:
        async def _run() -> None:
            await self._client.start(self._token)

        def _run_gateway() -> None:
            errors = (
                OSError,
                RuntimeError,
                TimeoutError,
                ValueError,
                self._discord.DiscordException,
            )
            failure: BaseException | None = None
            try:
                self._loop.run_until_complete(_run())
            except errors as exc:
                failure = exc
            finally:
                try:
                    self._loop.run_until_complete(self._client.close())
                except errors as exc:
                    if failure is None:
                        failure = exc
            if failure is not None:
                message = f"discord gateway failed: {failure}"
                self._connection_error = message
                self._connected = False
                self._queue.put({"t": "CONNECTION_ERROR", "d": {"error": message}})
                self._ready.set()

        self._thread = threading.Thread(target=_run_gateway, daemon=True)
        self._thread.start()
        self._await_ready()

    def _await_ready(self, timeout: float = 30) -> None:
        if not self._ready.wait(timeout=timeout):
            close_error: BaseException | None = None
            loop = self._loop
            client = self._client
            if (
                loop is not None
                and client is not None
                and not loop.is_closed()
                and loop.is_running()
            ):
                try:
                    asyncio.run_coroutine_threadsafe(client.close(), loop).result(10)
                except (
                    self._discord.HTTPException,
                    OSError,
                    RuntimeError,
                    TimeoutError,
                    ValueError,
                ) as exc:
                    close_error = exc
            raise DiscordStartupError(
                "Discord gateway did not become ready; check the token and gateway "
                "connection before accepting traffic."
            ) from close_error
        if self._connection_error:
            if self._thread is not None:
                self._thread.join(timeout=5)
            raise DiscordStartupError(self._connection_error)
        if self._startup_error:
            raise DiscordStartupError(self._startup_error)

    def recv(self, timeout: float = 1.0) -> dict[str, Any] | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def send_message(
        self,
        channel_id: str,
        text: str,
        *,
        reply_to: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
        components: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        async def _send() -> dict[str, Any]:
            channel = self._client.get_channel(int(channel_id))
            if channel is None:
                raise RuntimeError("discord channel not found")
            reference = None
            if reply_to:
                reference = self._discord.MessageReference(
                    message_id=int(reply_to),
                    channel_id=channel.id,
                    fail_if_not_exists=False,
                )
            message = await channel.send(content=text, reference=reference)
            return {"message_id": str(message.id)}

        try:
            return asyncio.run_coroutine_threadsafe(_send(), self._loop).result(30)
        except (
            self._discord.HTTPException,
            OSError,
            RuntimeError,
            TimeoutError,
            ValueError,
        ) as exc:
            status = int(getattr(exc, "status", 0) or 0)
            retry_after = getattr(exc, "retry_after", None)
            raise DiscordTransportError(
                status=status,
                retry_after=float(retry_after) if retry_after is not None else None,
                message=str(exc),
                unknown=isinstance(exc, TimeoutError),
            ) from exc

    def defer_interaction(self, interaction_id: str, token: str) -> None:
        del token
        interaction = self._interactions.get(str(interaction_id))
        if interaction is None:
            raise DiscordTransportError(
                status=0, message="interaction is not cached", unknown=True
            )

        async def _defer() -> None:
            await interaction.response.defer(thinking=True)

        try:
            asyncio.run_coroutine_threadsafe(_defer(), self._loop).result(10)
        except (
            self._discord.HTTPException,
            OSError,
            RuntimeError,
            TimeoutError,
            ValueError,
        ) as exc:
            self._interactions.pop(str(interaction_id), None)
            raise DiscordTransportError(
                status=0, message=str(exc), unknown=True
            ) from exc

    def send_interaction_followup(
        self, interaction_id: str, token: str, text: str
    ) -> None:
        del token
        interaction = self._interactions.get(str(interaction_id))
        if interaction is None:
            raise DiscordTransportError(
                status=0, message="interaction is not cached", unknown=True
            )

        async def _followup() -> None:
            await interaction.followup.send(content=text)

        try:
            asyncio.run_coroutine_threadsafe(_followup(), self._loop).result(10)
        except (
            self._discord.HTTPException,
            OSError,
            RuntimeError,
            TimeoutError,
            ValueError,
        ) as exc:
            raise DiscordTransportError(
                status=0, message=str(exc), unknown=True
            ) from exc
        finally:
            self._interactions.pop(str(interaction_id), None)

    def discard_interaction(self, interaction_id: str) -> None:
        self._interactions.pop(str(interaction_id), None)

    def close(self) -> None:
        self._interactions.clear()
        loop = self._loop
        if loop.is_closed():
            return
        thread = self._thread
        failure: BaseException | None = None
        if thread is not None and thread.is_alive() and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self._client.close(), loop).result(10)
            except (
                self._discord.HTTPException,
                OSError,
                RuntimeError,
                TimeoutError,
                ValueError,
            ) as exc:
                failure = exc
        if thread is not None and thread.is_alive():
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=10)
        if not loop.is_running() and not loop.is_closed():
            loop.close()
        if failure is not None:
            raise failure
