import json
import re


def parse_json_output(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Empty output received from LLM.")

    cleaned = text.strip()

    # Strip markdown code fences
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    # Extract the first {...} block
    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)

    # Remove trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fix unescaped newlines inside string values
        cleaned = re.sub(r'(?<!\\)\n', ' ', cleaned)
        # Fix unescaped quotes inside string values
        cleaned = re.sub(r'(?<=: ")(.+?)(?="[,\}])', 
                        lambda m: m.group(0).replace('"', '\\"'), cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Last resort: extract fields manually
            score = re.search(r'"score"\s*:\s*([\d.]+)', cleaned)
            feedback = re.search(r'"feedback"\s*:\s*"(.+?)"(?=\s*,\s*")', cleaned, re.DOTALL)
            improvements = re.findall(r'"([^"]{10,})"', cleaned)
            
            if score:
                return {
                    "score": float(score.group(1)),
                    "feedback": feedback.group(1).strip() if feedback else "See improvements below.",
                    "improvements": improvements[1:4] if len(improvements) > 1 else ["Review your answer for more detail."]
                }
            
            raise ValueError(f"Failed to parse JSON from LLM output.\nRaw text:\n{cleaned}")