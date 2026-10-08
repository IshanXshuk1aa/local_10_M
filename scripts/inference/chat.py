import argparse
import sys
import torch
import logging
from pathlib import Path

from ps10m.models.components import PS10MModel
from ps10m.models.config import PS10MConfig
from ps10m.tokenizer.bpe import SentencePieceTokenizer
from ps10m.generation.generate import generate_text

logger = logging.getLogger(__name__)

def load_system(checkpoint_path: str, tokenizer_path: str, device: torch.device):
    logger.info(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = SentencePieceTokenizer(model_path=tokenizer_path)
    
    logger.info(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    config = PS10MConfig()
    model = PS10MModel(config)
    
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(device)
    model.eval()
    
    return model, tokenizer

def main():
    parser = argparse.ArgumentParser(description="PS-10M Conversational Coding Assistant")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer.model", help="Path to tokenizer model")
    parser.add_argument("--temperature", type=float, default=0.2, help="Generation temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max tokens to generate")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, mps)")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    
    if args.device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            try:
                import torch_directml
                if torch_directml.is_available():
                    device = torch_directml.device()
                else:
                    device = torch.device("cpu")
            except ImportError:
                device = torch.device("cpu")
    else:
        device = torch.device(args.device)
        
    logger.info(f"Using device: {device}")
    
    try:
        model, tokenizer = load_system(args.checkpoint, args.tokenizer, device)
    except Exception as e:
        logger.error(f"Failed to load model or tokenizer: {e}")
        sys.exit(1)
        
    print("\n" + "="*50)
    print("PS-10M Coding Assistant")
    print("Type 'quit' or 'exit' to end the session.")
    print("Type 'clear' to reset conversation history.")
    print("="*50 + "\n")
    
    conversation_history = ""
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.strip().lower() in ["quit", "exit"]:
                break
            if user_input.strip().lower() == "clear":
                conversation_history = ""
                print("Conversation history cleared.")
                continue
            if not user_input.strip():
                continue
                
            # Append to history
            prompt = f"<user>\n{user_input}\n<assistant>\n"
            full_prompt = conversation_history + prompt
            
            print(f"Assistant: ", end="", flush=True)
            
            # For simplicity, we just generate the whole response in one go.
            # In a production system we'd stream it, but generate_text returns a string.
            eos_id = tokenizer.eos_id
            try:
                user_token_id = tokenizer.token_to_id("<user>")
                if user_token_id != tokenizer.unk_id:
                    eos_id = [tokenizer.eos_id, user_token_id]
            except Exception:
                pass
                
            response = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=full_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                eos_token_id=eos_id,
                device=device,
                add_bos=True if not conversation_history else False
            )
            
            print(response)
            
            # Update history
            conversation_history = full_prompt + response + "\n"
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
