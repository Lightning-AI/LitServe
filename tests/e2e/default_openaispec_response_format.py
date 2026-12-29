import litserve as ls
from litserve import OpenAISpec
from litserve.test_examples.openai_spec_example import TestAPIWithStructuredOutput

if __name__ == "__main__":
    api = TestAPIWithStructuredOutput(spec=OpenAISpec(supports_json_schema=True))
    server = ls.LitServer(api, fast_queue=True)
    server.run()
