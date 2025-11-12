#!/usr/bin/env python3
"""
Interactive Multi-Turn Chat with xAI Grok
Powered by xAI Grok with Agentic Tool Calling + Vision API

Architecture: JSONL-based message storage (No Assumed State principle)
- Each message stored as JSONL line (ground truth)
- Conversation rebuilt from disk on each turn
- Fresh API call per turn (no persistent chat object state)

Features:
- Autonomous web search and X (Twitter) search
- Image analysis with Vision API
- Code execution capabilities
- Persistent conversation history with resume functionality
- Multiple Grok model support

Author: https://github.com/jchan2787/xai-grok-python-cli-bot
Date: 2025-11-08
"""

import os
import sys
import json
import base64
import uuid
import argparse
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv
from io import BytesIO

# Import xAI SDK components
try:
    from xai_sdk import Client
    from xai_sdk.chat import user, system, image as xai_image
    from xai_sdk.tools import web_search, x_search, code_execution
except ImportError as e:
    print("Error: xAI SDK not found or outdated.")
    print("Please install/update: pip install xai-sdk>=1.4.0")
    sys.exit(1)

# Import PIL for image preprocessing
try:
    from PIL import Image
except ImportError:
    print("Error: Pillow not found.")
    print("Please install: pip install Pillow")
    sys.exit(1)


class GrokChat:
    """Interactive chat session with customizable persona powered by xAI Grok"""

    AVAILABLE_MODELS = ["grok-4", "grok-4-fast", "grok-4-fast-non-reasoning"]

    def __init__(self, model: str = "grok-4-fast", persona_file: str = None):
        """
        Initialize the chat session

        Args:
            model: Grok model to use (default: grok-4-fast)
            persona_file: Optional path to custom persona file
        """
        # Load environment variables from .env in current directory
        env_path = Path(__file__).parent / ".env"
        if not env_path.exists():
            print(f"Error: .env file not found at {env_path}")
            print("Please create .env with XAI_API_KEY=your_key_here")
            print("See .env.example for template")
            sys.exit(1)

        load_dotenv(env_path)

        # Get API key
        api_key = os.getenv("XAI_API_KEY")
        if not api_key:
            print("Error: XAI_API_KEY not found in .env file")
            sys.exit(1)

        # Initialize xAI client with extended timeout
        print("Initializing xAI client...")
        self.client = Client(api_key=api_key, timeout=3600)

        # Load persona
        if persona_file:
            persona_path = Path(persona_file)
        else:
            persona_path = Path(__file__).parent / "personas" / "default_assistant.md"

        if not persona_path.exists():
            print(f"Error: Persona file not found at {persona_path}")
            sys.exit(1)

        print(f"Loading persona from {persona_path.name}...")
        with open(persona_path, 'r', encoding='utf-8') as f:
            self.system_prompt = f.read()

        # Setup storage
        self.storage_dir = Path(__file__).parent / "conversations"
        self.storage_dir.mkdir(exist_ok=True)

        # Conversation state
        self.conversation_id = None
        self.conversation_dir = None
        self.messages_file = None

        # Configuration
        self.model = model if model in self.AVAILABLE_MODELS else "grok-4-fast"
        self.max_history = 50  # Keep last N messages in context window

        print("\n" + "="*60)
        print("xAI Grok Interactive Chat - Ready")
        print("="*60)
        print(f"\nCurrent Model: {self.model}")
        print("\nCommands:")
        print("  - Type normally for text messages")
        print("  - 'image:<path>' to analyze an image")
        print("  - '/model <name>' to switch model (grok-4, grok-4-fast)")
        print("  - '/list' to show all conversations")
        print("  - '/resume <id>' to resume a conversation")
        print("  - '/new' to start a new conversation")
        print("  - 'exit' or 'quit' to end session")
        print("\nAssistant ready. Grok will autonomously search when needed.\n")

    def _list_conversations(self):
        """List all existing conversations"""
        conversations = []

        for conv_dir in sorted(self.storage_dir.iterdir()):
            if not conv_dir.is_dir():
                continue

            metadata_file = conv_dir / "metadata.json"
            messages_file = conv_dir / "messages.jsonl"

            if not metadata_file.exists():
                continue

            try:
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)

                # Count messages
                message_count = 0
                if messages_file.exists():
                    with open(messages_file, 'r', encoding='utf-8') as f:
                        message_count = sum(1 for line in f if line.strip())

                conversations.append({
                    "id": metadata["id"],
                    "created_at": metadata["created_at"],
                    "message_count": message_count
                })
            except (json.JSONDecodeError, KeyError):
                continue

        return conversations

    def _display_conversation_history(self, num_pairs: int = 5):
        """
        Display the last N message pairs from the conversation history

        Args:
            num_pairs: Number of user-assistant message pairs to display (default: 5)
        """
        messages = self._load_messages()

        if not messages:
            print("  (No previous messages)")
            return

        # Calculate how many messages to show
        # We want to show num_pairs of exchanges, which means num_pairs * 2 messages
        # But we need to make sure we start with a user message
        target_count = num_pairs * 2

        # Find the starting point - we want to start with a user message
        start_idx = max(0, len(messages) - target_count)

        # Adjust start_idx to begin with a user message
        while start_idx < len(messages) and messages[start_idx]["role"] != "user":
            start_idx += 1

        # Get the messages to display
        display_messages = messages[start_idx:]

        if len(display_messages) > target_count:
            print("  ...past messages")

        # Display each message
        for msg in display_messages:
            role = msg["role"]
            content = msg["content"]

            # Truncate very long messages for readability
            if len(content) > 200:
                content = content[:200] + "..."

            # Format based on role
            if role == "user":
                print(f"\n  You: {content}")
            elif role == "assistant":
                print(f"  Pixl: {content}")

    def _resume_conversation(self, conversation_id: str) -> bool:
        """
        Resume an existing conversation

        Args:
            conversation_id: Conversation ID to resume

        Returns:
            bool: True if successful, False otherwise
        """
        conv_dir = self.storage_dir / conversation_id

        if not conv_dir.exists():
            print(f"\n✗ Conversation '{conversation_id}' not found")
            return False

        messages_file = conv_dir / "messages.jsonl"
        metadata_file = conv_dir / "metadata.json"

        if not messages_file.exists() or not metadata_file.exists():
            print(f"\n✗ Conversation '{conversation_id}' is corrupted (missing files)")
            return False

        # Set conversation state
        self.conversation_id = conversation_id
        self.conversation_dir = conv_dir
        self.messages_file = messages_file

        # Load message count
        message_count = 0
        with open(messages_file, 'r', encoding='utf-8') as f:
            message_count = sum(1 for line in f if line.strip())

        print(f"\n✓ Resumed conversation: {conversation_id}")
        print(f"  Messages in history: {message_count}")

        # Display conversation history
        self._display_conversation_history(num_pairs=5)
        print()

        return True

    def _start_conversation(self):
        """Start a new conversation with fresh JSONL file"""
        self.conversation_id = str(uuid.uuid4())[:8]
        self.conversation_dir = self.storage_dir / self.conversation_id
        self.conversation_dir.mkdir(exist_ok=True)
        self.messages_file = self.conversation_dir / "messages.jsonl"

        # Create metadata file
        metadata = {
            "id": self.conversation_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "system_prompt": self.system_prompt
        }
        with open(self.conversation_dir / "metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

        print(f"\n✓ Started new conversation: {self.conversation_id}\n")

    def _append_message(self, role: str, content: str, image_data: dict = None,
                       input_tokens: int = 0, output_tokens: int = 0):
        """
        Append message to JSONL file (atomic write - ground truth)

        Args:
            role: "user" or "assistant"
            content: Message text content
            image_data: Optional dict with image_url and detail
            input_tokens: Token count for input
            output_tokens: Token count for output
        """
        message = {
            "id": str(uuid.uuid4()),
            "role": role,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "content": content,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }

        if image_data:
            message["image"] = image_data

        # Atomic append to JSONL
        line = json.dumps(message) + "\n"
        with open(self.messages_file, 'a', encoding='utf-8') as f:
            f.write(line)

    def _load_messages(self, last_n: int = None):
        """
        Load messages from JSONL file (deterministic reconstruction)

        Args:
            last_n: Optional limit to last N messages

        Returns:
            List of message dictionaries
        """
        if not self.messages_file.exists():
            return []

        messages = []
        with open(self.messages_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    messages.append(msg)
                except json.JSONDecodeError as e:
                    print(f"⚠️  Warning: Skipping corrupted line: {e}")
                    continue

        # Return last N if specified
        if last_n is not None:
            return messages[-last_n:]
        return messages

    def _build_chat_messages(self, history_messages: list):
        """
        Build xAI chat messages array from JSONL history

        Structure:
        - System message (persona/instructions)
        - Full chat history (user + assistant alternating)
        - Latest user message (included in history)

        Images are ONLY included in the most recent user message to avoid
        exponential message size growth. Previous images are referenced in
        text but not re-sent to stay under gRPC 4 MB limit.

        Args:
            history_messages: List of message dicts from JSONL

        Returns:
            List of xAI SDK message objects
        """
        from xai_sdk.chat import assistant

        chat_messages = []

        # Add system message first (persona/instructions)
        chat_messages.append(system(self.system_prompt))

        # Find index of last message (to determine if we should include images)
        last_msg_index = len(history_messages) - 1

        # Add full conversation history (user AND assistant messages)
        for idx, msg in enumerate(history_messages):
            if msg["role"] == "user":
                is_last_message = (idx == last_msg_index)

                # Only include image in the LAST user message to avoid message size explosion
                if "image" in msg and is_last_message:
                    img_data = msg["image"]
                    chat_messages.append(
                        user(
                            msg["content"],
                            xai_image(image_url=img_data["image_url"], detail=img_data.get("detail", "high"))
                        )
                    )
                else:
                    # Include text only (strip image from history to save space)
                    chat_messages.append(user(msg["content"]))

            elif msg["role"] == "assistant":
                # Include assistant responses for context retention
                chat_messages.append(assistant(msg["content"]))

        return chat_messages

    def _detect_mime_type(self, file_path: Path) -> str:
        """Detect MIME type from file extension"""
        ext = file_path.suffix.lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png'
        }
        return mime_types.get(ext, 'image/jpeg')

    def _encode_image(self, image_path: str) -> tuple[str, str]:
        """
        Encode image to base64 data URI with preprocessing to stay under gRPC limits

        The xAI gRPC server has a 4 MB message size limit. Since base64 encoding
        inflates size by ~33%, we need to ensure the final encoded image + message
        overhead stays well under 4 MB. Target: ~2 MB max encoded size.

        Returns:
            tuple[str, str]: (data_uri, error_message)
        """
        path = Path(image_path)

        # Validate existence
        if not path.exists():
            return None, f"Error: Image not found at {image_path}"

        # Validate format
        if path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            return None, "Error: Only JPG/JPEG and PNG images are supported"

        # Preprocess and encode
        try:
            # Open image
            img = Image.open(path)
            original_size = path.stat().st_size / 1024  # KB

            # Convert RGBA to RGB if needed (for JPEG compatibility)
            if img.mode == 'RGBA':
                # Create white background
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])  # Use alpha channel as mask
                img = background
            elif img.mode not in ['RGB', 'L']:
                img = img.convert('RGB')

            # Target max size: 2 MB base64-encoded (~1.5 MB binary)
            MAX_ENCODED_SIZE_KB = 2048  # 2 MB
            TARGET_BINARY_SIZE_KB = 1500  # ~1.5 MB to leave headroom

            # Start with original image
            output = BytesIO()
            quality = 95

            # If image is already small, use it as-is with high quality
            if original_size <= TARGET_BINARY_SIZE_KB:
                img.save(output, format='JPEG', quality=quality, optimize=True)
            else:
                # Need to resize/compress
                # Calculate target dimensions to reduce file size
                scale_factor = (TARGET_BINARY_SIZE_KB / original_size) ** 0.5  # Square root for 2D scaling
                new_width = int(img.width * scale_factor)
                new_height = int(img.height * scale_factor)

                # Resize with high-quality resampling
                img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

                # Iteratively compress until under target size
                for quality in [95, 85, 75, 65]:
                    output = BytesIO()
                    img_resized.save(output, format='JPEG', quality=quality, optimize=True)

                    if output.tell() <= TARGET_BINARY_SIZE_KB * 1024:
                        break

            # Get binary data
            output.seek(0)
            image_bytes = output.read()
            final_size_kb = len(image_bytes) / 1024

            # Base64 encode
            encoded = base64.b64encode(image_bytes).decode("utf-8")
            encoded_size_kb = len(encoded) / 1024

            # Verify we're under limit (with safety margin)
            if encoded_size_kb > MAX_ENCODED_SIZE_KB:
                return None, f"Error: Image too large after compression ({encoded_size_kb:.1f} KB encoded). Try a smaller image."

            data_uri = f"data:image/jpeg;base64,{encoded}"

            print(f"  Original: {original_size:.1f} KB → Processed: {final_size_kb:.1f} KB → Encoded: {encoded_size_kb:.1f} KB")

            return data_uri, None

        except Exception as e:
            return None, f"Error processing image: {e}"

    def _send_message(self, user_content: str, image_data: dict = None):
        """
        Main message flow following "No Ass" principle:
        1. Save user message to JSONL (ground truth)
        2. Load message history from JSONL
        3. Build fresh chat messages array
        4. Create fresh chat session and stream response
        5. Save assistant response to JSONL

        Args:
            user_content: User's text input
            image_data: Optional dict with image_url and detail
        """
        # Ensure conversation started
        if not self.conversation_id:
            self._start_conversation()

        # 1. Save user message to JSONL (ground truth)
        self._append_message("user", user_content, image_data=image_data)

        # 2. Load message history from JSONL (deterministic reconstruction)
        history = self._load_messages(last_n=self.max_history)

        # 3. Build fresh chat messages array
        chat_messages = self._build_chat_messages(history)

        # 4. Create FRESH chat session (no persistent state)
        chat = self.client.chat.create(
            model=self.model,
            tools=[
                web_search(),
                x_search(),
                code_execution()
            ]
        )

        # Append all messages to fresh chat
        for msg in chat_messages:
            chat.append(msg)

        # 5. Stream response
        print("\nAssistant: ", end="", flush=True)

        assistant_content = ""
        input_tokens = 0
        output_tokens = 0
        is_thinking = True

        try:
            for response, chunk in chat.stream():
                # Show server-side tool calls in real-time
                if hasattr(chunk, 'tool_calls') and chunk.tool_calls:
                    for tool_call in chunk.tool_calls:
                        if hasattr(tool_call, 'function'):
                            print(f"\n[🔧 Calling: {tool_call.function.name}]", flush=True)
                            if hasattr(tool_call.function, 'arguments'):
                                print(f"    Arguments: {tool_call.function.arguments}", flush=True)

                # Show reasoning tokens
                if hasattr(response, 'usage') and response.usage and hasattr(response.usage, 'reasoning_tokens'):
                    if response.usage.reasoning_tokens and is_thinking:
                        print(f"\r[💭 Thinking... {response.usage.reasoning_tokens} tokens]", end="", flush=True)

                # Switch to response mode when content starts
                if hasattr(chunk, 'content') and chunk.content and is_thinking:
                    print("\n\nAssistant: ", end="", flush=True)
                    is_thinking = False

                # Stream response content
                if hasattr(chunk, 'content') and chunk.content and not is_thinking:
                    text = chunk.content
                    print(text, end="", flush=True)
                    assistant_content += text

            # Extract token counts
            if hasattr(response, 'usage') and response.usage:
                usage = response.usage
                input_tokens = usage.prompt_tokens if hasattr(usage, 'prompt_tokens') else 0
                output_tokens = usage.completion_tokens if hasattr(usage, 'completion_tokens') else 0

            print("\n")

            # Show citations if available
            if hasattr(response, 'citations') and response.citations:
                print(f"\n[📚 Citations: {len(response.citations)}]")
                for i, citation in enumerate(response.citations[:3], 1):
                    print(f"  {i}. {citation}")

            # Show token usage
            if hasattr(response, 'usage') and response.usage:
                usage = response.usage
                print(f"\n[📊 Tokens - Prompt: {usage.prompt_tokens if hasattr(usage, 'prompt_tokens') else 'N/A'}, "
                      f"Completion: {usage.completion_tokens if hasattr(usage, 'completion_tokens') else 'N/A'}, "
                      f"Reasoning: {usage.reasoning_tokens if hasattr(usage, 'reasoning_tokens') else 'N/A'}]")

                if hasattr(usage, 'prompt_image_tokens') and usage.prompt_image_tokens:
                    print(f"[🖼️  Image tokens: {usage.prompt_image_tokens}]")

            print()

        except KeyboardInterrupt:
            print("\n\n[Interrupted by user]")
            return
        except Exception as e:
            print(f"\n\nError during streaming: {e}")
            import traceback
            traceback.print_exc()
            return

        # 6. Save assistant response to JSONL (ground truth)
        self._append_message("assistant", assistant_content,
                           input_tokens=input_tokens, output_tokens=output_tokens)

    def _handle_text_message(self, text: str):
        """Handle a text-only message"""
        self._send_message(text)

    def _handle_image_message(self, image_path: str):
        """Handle an image message with user prompt"""
        # Encode image
        data_uri, error = self._encode_image(image_path)
        if error:
            print(error)
            return

        print(f"✓ Image loaded: {Path(image_path).name} ({Path(image_path).stat().st_size / 1024:.1f} KB)")

        # Get caption/analysis prompt from user
        prompt = input("What should I do with this image? ")
        if not prompt.strip():
            prompt = "Analyze this image in detail."

        # Send with image data
        image_data = {
            "image_url": data_uri,
            "detail": "high"
        }
        self._send_message(prompt, image_data=image_data)

    def run(self):
        """Main interactive loop"""
        try:
            while True:
                # Get user input
                try:
                    user_input = input("You: ").strip()
                except EOFError:
                    print("\n[Session ended]")
                    break

                # Handle empty input
                if not user_input:
                    continue

                # Handle exit command
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("\nGoodbye!\n")
                    break

                # Handle /list command
                if user_input.lower() == '/list':
                    conversations = self._list_conversations()
                    if not conversations:
                        print("\nNo conversations found.\n")
                    else:
                        print(f"\nFound {len(conversations)} conversation(s):\n")
                        for conv in conversations:
                            created = conv["created_at"][:19].replace('T', ' ')  # Format timestamp
                            current = " (current)" if conv["id"] == self.conversation_id else ""
                            print(f"  {conv['id']} - {created} - {conv['message_count']} messages{current}")
                        print()
                    continue

                # Handle /resume command
                if user_input.lower().startswith('/resume'):
                    parts = user_input.split(maxsplit=1)
                    if len(parts) == 1:
                        print("\nUsage: /resume <conversation_id>")
                        print("Use /list to see available conversations\n")
                    else:
                        conv_id = parts[1].strip()
                        self._resume_conversation(conv_id)
                    continue

                # Handle /new command
                if user_input.lower() == '/new':
                    self._start_conversation()
                    continue

                # Handle /model command
                if user_input.lower().startswith('/model'):
                    parts = user_input.split(maxsplit=1)
                    if len(parts) == 1:
                        # Show current model
                        print(f"\nCurrent model: {self.model}")
                        print(f"Available models: {', '.join(self.AVAILABLE_MODELS)}\n")
                    else:
                        new_model = parts[1].strip()
                        if new_model in self.AVAILABLE_MODELS:
                            old_model = self.model
                            self.model = new_model
                            print(f"\n✓ Model switched: {old_model} → {self.model}\n")
                        else:
                            print(f"\n✗ Invalid model: {new_model}")
                            print(f"Available models: {', '.join(self.AVAILABLE_MODELS)}\n")
                    continue

                # Handle image input
                if user_input.lower().startswith('image:'):
                    image_path = user_input[6:].strip()
                    self._handle_image_message(image_path)

                # Handle text input
                else:
                    self._handle_text_message(user_input)

        except KeyboardInterrupt:
            print("\n\n[Session interrupted by user]\n")
        except Exception as e:
            print(f"\n\nFatal error: {e}")
            import traceback
            traceback.print_exc()


def main():
    """Entry point with CLI argument parsing"""
    parser = argparse.ArgumentParser(
        description="Interactive Chat powered by xAI Grok",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python grok_chat.py
  python grok_chat.py --model grok-4
  python grok_chat.py --resume ca6ae2b8
  python grok_chat.py -m grok-4 -r ca6ae2b8
  python grok_chat.py --persona personas/custom_persona.md

Available models:
  - grok-4                     (Higher quality, more expensive)
  - grok-4-fast                (Recommended for agentic workflows)
  - grok-4-fast-non-reasoning  (Faster, no reasoning tokens)

Runtime commands:
  /list          - Show all conversations
  /resume <id>   - Resume a conversation
  /new           - Start a new conversation
  /model [name]  - Show or switch model
  image:<path>   - Analyze an image
        """
    )

    parser.add_argument(
        '--model', '-m',
        type=str,
        default='grok-4-fast',
        choices=GrokChat.AVAILABLE_MODELS,
        help='Grok model to use (default: grok-4-fast)'
    )

    parser.add_argument(
        '--resume', '-r',
        type=str,
        metavar='CONVERSATION_ID',
        help='Resume an existing conversation by ID'
    )

    parser.add_argument(
        '--persona', '-p',
        type=str,
        metavar='PERSONA_FILE',
        help='Path to custom persona file (default: personas/default_assistant.md)'
    )

    args = parser.parse_args()

    chat = GrokChat(model=args.model, persona_file=args.persona)

    # Resume conversation if specified
    if args.resume:
        if not chat._resume_conversation(args.resume):
            print("Starting new conversation instead...\n")

    chat.run()


if __name__ == "__main__":
    main()
