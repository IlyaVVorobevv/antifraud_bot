import json
import unittest
import httpx
from analyzer import FraudAnalyzer, local_analyze, parse_response, redact, format_result

class LocalTests(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(local_analyze('Завтра урок начинается в девять').risk, 'low')
    def test_secret(self):
        self.assertEqual(local_analyze('Сообщите код из SMS').risk, 'high')
    def test_transfer(self):
        self.assertEqual(local_analyze('Переведите деньги на безопасный счёт').risk, 'high')
    def test_warning(self):
        self.assertEqual(local_analyze('Не сообщайте никому код').risk, 'low')
    def test_link(self):
        self.assertEqual(local_analyze('Перейдите по ссылке').risk, 'medium')
    def test_redact(self):
        result = redact('Код 123456, телефон +7 (999) 123-45-67, email test@example.com, https://example.com/a')
        for secret in ['123456', '999', 'test@example.com', 'https://']:
            self.assertNotIn(secret, result)
    def test_bad_json(self):
        for raw in ['oops', '{"risk":"safe","reasons":[]}', '{"risk":"high","reasons":["fake"]}', '{"risk":"high","reasons":[]}']:
            with self.assertRaises(ValueError):
                parse_response(raw)
    def test_fenced_json(self):
        self.assertEqual(parse_response('```json\n{"risk":"medium","reasons":["link"]}\n```').risk, 'medium')
    def test_safety_warning(self):
        self.assertIn('не гарантия безопасности', format_result(local_analyze('Привет')))

class APITests(unittest.IsolatedAsyncioTestCase):
    async def test_hybrid(self):
        def handler(req):
            self.assertEqual(req.headers['Authorization'], 'Bearer test-key')
            self.assertEqual(str(req.url), 'https://openrouter.ai/api/v1/chat/completions')
            data = json.loads(req.content)
            self.assertNotIn('123456', data['messages'][1]['content'])
            return httpx.Response(200, json={'choices':[{'message':{'content':'{"risk":"low","reasons":[]}'}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await FraudAnalyzer(client, 'test-key', 'test').analyze('Сообщите код 123456')
        self.assertEqual((result.risk, result.source), ('high','hybrid'))
    async def test_llm_elevates(self):
        def handler(req):
            return httpx.Response(200, json={'choices':[{'message':{'content':'{"risk":"medium","reasons":["other"]}'}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await FraudAnalyzer(client, 'key', 'test').analyze('Привет')
        self.assertEqual(result.risk, 'medium')
    async def test_fallback(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(429))) as client:
            result = await FraudAnalyzer(client, 'key', 'test').analyze('Сообщите код')
        self.assertEqual((result.risk, result.source), ('high','fallback'))
    async def test_invalid_fallback(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200,json={'choices':[]}))) as client:
            result = await FraudAnalyzer(client, 'key', 'test').analyze('Привет')
        self.assertEqual(result.source, 'fallback')
    async def test_no_consent_no_network(self):
        def handler(req):
            self.fail('External API should not be called')
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await FraudAnalyzer(client, 'key', 'test').analyze('Привет', use_llm=False)
        self.assertEqual(result.source, 'rules')

if __name__ == '__main__':
    unittest.main()
