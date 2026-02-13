"""
Tests for utils/response.py - Response parsing and text utilities.
"""
import pytest
from utils.response import (
    wrap_code,
    is_valid_python_script,
    extract_jsons,
    trim_long_string,
    extract_code,
    extract_text_up_to_code,
    format_code,
)


class TestWrapCode:
    """Tests for wrap_code function."""
    
    def test_wrap_python_code(self):
        """Test wrapping Python code."""
        code = "print('hello')"
        wrapped = wrap_code(code)
        
        assert wrapped == "```python\nprint('hello')\n```"
    
    def test_wrap_with_custom_language(self):
        """Test wrapping with custom language tag."""
        code = "console.log('hello')"
        wrapped = wrap_code(code, lang="javascript")
        
        assert wrapped == "```javascript\nconsole.log('hello')\n```"
    
    def test_wrap_multiline_code(self):
        """Test wrapping multiline code."""
        code = "def foo():\n    return 42"
        wrapped = wrap_code(code)
        
        assert "```python" in wrapped
        assert code in wrapped
        assert wrapped.endswith("```")


class TestIsValidPythonScript:
    """Tests for is_valid_python_script function."""
    
    def test_valid_simple_script(self):
        """Test valid simple Python script."""
        script = "x = 1\nprint(x)"
        assert is_valid_python_script(script) == True
    
    def test_valid_function_definition(self):
        """Test valid function definition."""
        script = "def foo():\n    return 42"
        assert is_valid_python_script(script) == True
    
    def test_valid_class_definition(self):
        """Test valid class definition."""
        script = "class Foo:\n    def __init__(self):\n        pass"
        assert is_valid_python_script(script) == True
    
    def test_invalid_syntax_error(self):
        """Test invalid script with syntax error."""
        script = "def foo(\n    return 42"  # Missing closing paren
        assert is_valid_python_script(script) == False
    
    def test_invalid_indentation_error(self):
        """Test invalid script with indentation error."""
        script = "def foo():\nreturn 42"  # Missing indentation
        assert is_valid_python_script(script) == False
    
    def test_empty_script(self):
        """Test empty script is valid."""
        script = ""
        assert is_valid_python_script(script) == True
    
    def test_valid_import(self):
        """Test valid import statement."""
        script = "import pandas as pd\nimport numpy as np"
        assert is_valid_python_script(script) == True


class TestExtractJsons:
    """Tests for extract_jsons function."""
    
    def test_single_json(self):
        """Test extracting a single JSON object."""
        text = 'Here is the result: {"key": "value"}'
        jsons = extract_jsons(text)
        
        assert len(jsons) == 1
        assert jsons[0] == {"key": "value"}
    
    def test_multiple_jsons(self):
        """Test extracting multiple JSON objects."""
        text = '{"a": 1} and {"b": 2}'
        jsons = extract_jsons(text)
        
        assert len(jsons) == 2
        assert {"a": 1} in jsons
        assert {"b": 2} in jsons
    
    def test_json_with_nested_values(self):
        """Test extracting JSON with nested values."""
        text = '{"number": 42, "bool": true, "null": null}'
        jsons = extract_jsons(text)
        
        assert len(jsons) == 1
        assert jsons[0]["number"] == 42
        assert jsons[0]["bool"] == True
        assert jsons[0]["null"] is None
    
    def test_no_json(self):
        """Test when there's no JSON in text."""
        text = "Just some regular text"
        jsons = extract_jsons(text)
        
        assert len(jsons) == 0
    
    def test_invalid_json_ignored(self):
        """Test that invalid JSON is ignored."""
        text = '{"valid": "json"} and {invalid}'
        jsons = extract_jsons(text)
        
        assert len(jsons) == 1
        assert jsons[0] == {"valid": "json"}
    
    def test_missing_closing_brace_recovery(self):
        """Test recovery when closing brace is missing."""
        text = '{"key": "value"'
        jsons = extract_jsons(text)
        
        # Function should try adding closing brace
        assert len(jsons) == 1
        assert jsons[0] == {"key": "value"}


class TestTrimLongString:
    """Tests for trim_long_string function."""
    
    def test_short_string_unchanged(self):
        """Test short string is unchanged."""
        short = "short string"
        result = trim_long_string(short)
        
        assert result == short
    
    def test_long_string_truncated(self):
        """Test long string is truncated."""
        long = "x" * 10000
        result = trim_long_string(long, threshold=5100, k=2500)
        
        assert len(result) < len(long)
        assert "truncated" in result.lower()
    
    def test_threshold_boundary(self):
        """Test string exactly at threshold."""
        at_threshold = "x" * 5100
        result = trim_long_string(at_threshold, threshold=5100)
        
        assert result == at_threshold  # Not truncated, equal to threshold
    
    def test_over_threshold(self):
        """Test string just over threshold."""
        over_threshold = "x" * 5101
        result = trim_long_string(over_threshold, threshold=5100, k=2500)
        
        assert len(result) < len(over_threshold)
    
    def test_truncated_has_first_k(self):
        """Test truncated string contains first k chars."""
        chars = "ABCDEFGHIJ" * 1000
        result = trim_long_string(chars, threshold=100, k=50)
        
        assert result.startswith("ABCDEFGHIJ" * 5)
    
    def test_truncated_has_last_k(self):
        """Test truncated string contains last k chars."""
        chars = "A" * 4000 + "B" * 100
        result = trim_long_string(chars, threshold=1000, k=50)
        
        assert result.endswith("B" * 50)


class TestExtractCode:
    """Tests for extract_code function."""
    
    def test_extract_from_code_block(self):
        """Test extracting from markdown code block."""
        text = """
Here is the code:
```python
def foo():
    return 42
```
"""
        code = extract_code(text)
        
        assert "def foo():" in code
        assert "return 42" in code
    
    def test_extract_without_language_tag(self):
        """Test extracting code block without language tag."""
        text = """
```
x = 1
print(x)
```
"""
        code = extract_code(text)
        
        assert "x = 1" in code
        assert "print(x)" in code
    
    def test_extract_multiple_blocks(self):
        """Test extracting multiple code blocks."""
        text = """
```python
x = 1
```

```python
y = 2
```
"""
        code = extract_code(text)
        
        assert "x = 1" in code
        assert "y = 2" in code
    
    def test_extract_rejects_invalid_code(self):
        """Test that invalid Python code is rejected."""
        text = """
```python
def foo(:  # Invalid syntax
    return
```
"""
        code = extract_code(text)
        
        # Invalid code should not be included
        assert "def foo(:" not in code
    
    def test_extract_plain_code_no_backticks(self):
        """Test extracting code when backticks are missing."""
        text = "x = 1\nprint(x)"
        code = extract_code(text)
        
        # Should extract if it's valid Python
        assert "x = 1" in code


class TestExtractTextUpToCode:
    """Tests for extract_text_up_to_code function."""
    
    def test_extract_text_before_code(self):
        """Test extracting text before code block."""
        text = """
This is a description.
Here is the code:
```python
x = 1
```
"""
        result = extract_text_up_to_code(text)
        
        assert "This is a description" in result
        assert "```" not in result
    
    def test_no_code_block(self):
        """Test when there's no code block."""
        text = "Just some text without code"
        result = extract_text_up_to_code(text)
        
        assert result == ""
    
    def test_code_at_start(self):
        """Test when code block is at the start."""
        text = "```python\nx = 1\n```"
        result = extract_text_up_to_code(text)
        
        assert result == ""


class TestFormatCode:
    """Tests for format_code function."""
    
    def test_format_simple_code(self):
        """Test formatting simple code."""
        code = "x=1"
        formatted = format_code(code)
        
        # Black should add spaces around =
        assert "x = 1" in formatted
    
    def test_format_function(self):
        """Test formatting a function."""
        code = "def foo( x,y ):return x+y"
        formatted = format_code(code)
        
        assert "def foo" in formatted
    
    def test_format_invalid_code_unchanged(self):
        """Test that invalid code is returned unchanged."""
        code = "def foo(:"  # Invalid
        formatted = format_code(code)
        
        # Should return original since Black can't parse it
        assert formatted == code
    
    def test_format_multiline(self):
        """Test formatting multiline code."""
        code = "x=1\ny=2\nprint(x+y)"
        formatted = format_code(code)
        
        assert "x = 1" in formatted
        assert "y = 2" in formatted
