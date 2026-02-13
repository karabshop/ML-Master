#!/bin/bash
# ML-Master Test Runner
# Usage: ./run_tests.sh [options]
#
# Options:
#   -v, --verbose     Verbose output
#   -c, --coverage    Run with coverage report
#   --html            Generate HTML coverage report
#   -f, --fast        Run only fast (unit) tests
#   -s, --specific    Run specific test file (e.g., -s test_metric.py)
#   -h, --help        Show this help message
#
# Examples:
#   ./run_tests.sh                    # Run all tests
#   ./run_tests.sh -v -c              # Run with verbose output and coverage
#   ./run_tests.sh -s test_metric.py  # Run only metric tests
#   ./run_tests.sh --html             # Generate HTML coverage report

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Defaults
VERBOSE=""
COVERAGE=""
HTML_REPORT=""
FAST_ONLY=""
SPECIFIC_TEST=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -v|--verbose)
            VERBOSE="-v"
            shift
            ;;
        -c|--coverage)
            COVERAGE="--cov=utils --cov=search --cov=agent --cov-report=term-missing"
            shift
            ;;
        --html)
            HTML_REPORT="--cov-report=html"
            shift
            ;;
        -f|--fast)
            FAST_ONLY="-m unit"
            shift
            ;;
        -s|--specific)
            SPECIFIC_TEST="tests/$2"
            shift 2
            ;;
        -h|--help)
            head -20 "$0" | tail -n +2 | sed 's/^# //'
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# Activate virtual environment if available
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

# Check if pytest is installed
if ! command -v pytest &> /dev/null; then
    echo -e "${RED}pytest is not installed. Installing...${NC}"
    pip install pytest pytest-cov
fi

# Build the pytest command
CMD="pytest"

if [ -n "$VERBOSE" ]; then
    CMD="$CMD $VERBOSE"
fi

if [ -n "$COVERAGE" ]; then
    CMD="$CMD $COVERAGE"
fi

if [ -n "$HTML_REPORT" ]; then
    CMD="$CMD $HTML_REPORT"
fi

if [ -n "$FAST_ONLY" ]; then
    CMD="$CMD $FAST_ONLY"
fi

if [ -n "$SPECIFIC_TEST" ]; then
    CMD="$CMD $SPECIFIC_TEST"
fi

echo -e "${GREEN}Running: $CMD${NC}"
echo "=============================================="

# Run tests
$CMD

# Check exit code
if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}=============================================="
    echo "All tests passed!"
    echo -e "==============================================${NC}"
else
    echo ""
    echo -e "${RED}=============================================="
    echo "Some tests failed!"
    echo -e "==============================================${NC}"
    exit 1
fi

# Open HTML report if generated
if [ -n "$HTML_REPORT" ] && [ -d "htmlcov" ]; then
    echo ""
    echo -e "${YELLOW}HTML coverage report generated: htmlcov/index.html${NC}"
    if command -v open &> /dev/null; then
        open htmlcov/index.html
    fi
fi
