#!/bin/bash

# Script to check dataset sizes and class balance in test evaluation results

echo "=========================================="
echo "DATASET SIZE AND BALANCE CHECK"
echo "=========================================="

# Find all test_eval JSON files
echo "Scanning for test evaluation files..."
TEST_FILES=$(find results -path "*/val_eval/*.json" | head -20)  # Limit to first 20 for quick check

if [ -z "$TEST_FILES" ]; then
    echo "No test evaluation files found!"
    exit 1
fi

echo "Found $(echo "$TEST_FILES" | wc -l) test evaluation files"
echo ""

# Check a few sample files
echo "Sample dataset analysis:"
echo "----------------------------------------"

for file in $TEST_FILES; do
    echo "File: $file"
    
    # Extract labels using jq (if available) or Python
    if command -v jq &> /dev/null; then
        # Using jq for JSON parsing
        LABELS=$(jq -r '.scores.labels[]?' "$file" 2>/dev/null || jq -r '.labels[]?' "$file" 2>/dev/null)
    else
        # Fallback to Python
        LABELS=$(python3 -c "
import json
try:
    with open('$file', 'r') as f:
        data = json.load(f)
    if 'scores' in data and 'labels' in data['scores']:
        labels = data['scores']['labels']
    elif 'labels' in data:
        labels = data['labels']
    else:
        print('No labels found')
        exit(1)
    print('\\n'.join(map(str, labels)))
except Exception as e:
    print(f'Error reading {file}: {e}')
    exit(1)
" 2>/dev/null)
    fi
    
    if [ $? -eq 0 ] && [ -n "$LABELS" ]; then
        # Count total samples and class distribution
        TOTAL=$(echo "$LABELS" | wc -l)
        CLASS_0=$(echo "$LABELS" | grep -c "^0$")
        CLASS_1=$(echo "$LABELS" | grep -c "^1$")
        
        echo "  Total samples: $TOTAL"
        echo "  Class 0 (negative): $CLASS_0"
        echo "  Class 1 (positive): $CLASS_1"
        
        if [ $TOTAL -gt 0 ]; then
            PERCENT_0=$(echo "scale=1; $CLASS_0 * 100 / $TOTAL" | bc -l 2>/dev/null || echo "N/A")
            PERCENT_1=$(echo "scale=1; $CLASS_1 * 100 / $TOTAL" | bc -l 2>/dev/null || echo "N/A")
            echo "  Balance: $PERCENT_0% negative, $PERCENT_1% positive"
        fi
        
        # Check if it's roughly 50/50
        if [ $TOTAL -gt 0 ]; then
            RATIO=$(echo "scale=2; $CLASS_1 / $TOTAL" | bc -l 2>/dev/null || echo "N/A")
            if [ "$RATIO" != "N/A" ]; then
                if (( $(echo "$RATIO > 0.45 && $RATIO < 0.55" | bc -l) )); then
                    echo "  ✓ Roughly balanced (50/50)"
                else
                    echo "  ⚠ Not balanced (ratio: $RATIO)"
                fi
            fi
        fi
    else
        echo "  Error: Could not read labels from file"
    fi
    
    echo ""
done

echo "=========================================="
echo "SUMMARY"
echo "=========================================="
echo "This script checked the first few test evaluation files."
echo "If you see 'Not balanced' warnings, your datasets may not be 50/50."
echo "This could explain why the random classifier baseline is not at P=0.5."
echo ""
echo "To check all files, run: find results -path '*/test_eval/*.json' | wc -l"
