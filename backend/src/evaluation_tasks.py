"""Fixed debugging tasks; the tests are withheld from generation prompts."""

DEBUG_TASKS = [
    ("mean_empty", "Fix this function so it returns 0 for an empty list and the arithmetic mean otherwise:\ndef mean(xs):\n    return sum(xs) / len(xs)", "assert mean([]) == 0\nassert mean([2, 4]) == 3\nassert mean([-3, 0, 3]) == 0"),
    ("even", "Fix this Python function so it returns True exactly for even integers:\ndef is_even(n):\n    return n % 2 == 1", "assert is_even(0) is True\nassert is_even(-2) is True\nassert is_even(3) is False\nassert is_even(-3) is False"),
    ("mutable_default", "Fix the shared default-list bug. Use append_item(x, items=None), append x, and return the list; mutate a supplied list in place.\ndef append_item(x, items=[]):\n    items.append(x)\n    return items", "assert append_item(1) == [1]\nassert append_item(2) == [2]\na = [3]\nassert append_item(4, a) is a\nassert a == [3, 4]"),
    ("off_by_one", "Fix factorial(n) for nonnegative integers:\ndef factorial(n):\n    result = 1\n    for i in range(1, n):\n        result *= i\n    return result", "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
    ("nested_alias", "Fix this function so each row is independent:\ndef grid(rows, cols):\n    return [[0] * cols] * rows", "a = grid(2, 3)\na[0][0] = 9\nassert a == [[9, 0, 0], [0, 0, 0]]\nassert grid(0, 2) == []"),
    ("missing_key", "Fix counts(words) so it counts every string, including first occurrences:\ndef counts(words):\n    d = {}\n    for w in words:\n        d[w] += 1\n    return d", "assert counts([]) == {}\nassert counts(['a', 'b', 'a']) == {'a': 2, 'b': 1}"),
    ("binary_search", "Fix binary_search(a, target) for sorted integers; return an index or -1. In the broken implementation lo=mid and hi=mid can stall. Return a complete function.", "assert binary_search([], 3) == -1\nassert binary_search([1, 3, 5], 5) == 2\nassert binary_search([1, 3, 5], 2) == -1\nassert binary_search([7], 7) == 0"),
    ("remove_items", "Fix remove_negatives(xs) which currently removes from xs while iterating. Return a new list of nonnegative integers and leave xs unchanged.", "a = [-1, -2, 0, 4, -5]\nassert remove_negatives(a) == [0, 4]\nassert a == [-1, -2, 0, 4, -5]\nassert remove_negatives([]) == []"),
    ("integer_division", "Fix percentage(part, total) so it returns a floating percentage, and returns 0.0 when total is zero:\ndef percentage(part, total):\n    return (part // total) * 100", "assert percentage(1, 4) == 25.0\nassert abs(percentage(1, 3) - 100/3) < 1e-9\nassert percentage(0, 0) == 0.0"),
    ("string_case", "Fix unique_words(text) so it returns sorted distinct lowercase whitespace-separated words. The buggy version uses set(text.lower()).", "assert unique_words('Cat dog cat DOG') == ['cat', 'dog']\nassert unique_words('') == []\nassert unique_words('Z a Z') == ['a', 'z']"),
]


def debugging_tasks():
    return [dict(id=f"debug/{name}", category="debug", prompt=prompt, tests=tests)
            for name, prompt, tests in DEBUG_TASKS]

def multilingual_tasks():
    """Authored smoke tests, distinct from SFT/preference/benchmark tasks."""
    translations = [
        ("java", "Java: static int sumEven(int[] a) { int s=0; for(int x:a) if(x%2==0) s+=x; return s; }",
         "sum_even(xs)", "assert sum_even([])==0\nassert sum_even([1,2,-4,6])==4\nassert sum_even([3,5])==0"),
        ("javascript", "JavaScript: function countAbove(a,n){ return a.filter(x=>x>n).length; }",
         "count_above(xs,n)", "assert count_above([],2)==0\nassert count_above([2,3,4,1],2)==2\nassert count_above([-2,0],-1)==1"),
        ("cpp", "C++: int firstNegative(const vector<int>& a){ for(int i=0;i<a.size();i++) if(a[i]<0) return i; return -1; }",
         "first_negative(xs)", "assert first_negative([])==-1\nassert first_negative([1,0,-2,-3])==2\nassert first_negative([-1])==0"),
        ("csharp", "C#: static string Repeat(string s, int n) { var r = new System.Text.StringBuilder(); for(int i=0;i<n;i++) r.Append(s); return r.ToString(); }",
         "repeat(s,n)", "assert repeat('ab',3)=='ababab'\nassert repeat('x',0)==''\nassert repeat('',5)==''"),
        ("php", "PHP: function countPositive($a){$n=0; foreach($a as $x){if($x>0)$n++;} return $n;}",
         "count_positive(xs)", "assert count_positive([])==0\nassert count_positive([-4,0,2,2])==2\nassert count_positive([-1])==0"),
        ("go", "Go: func SumOdd(a []int) int { s:=0; for _,x:=range a { if x%2!=0 { s+=x } }; return s }",
         "sum_odd(xs)", "assert sum_odd([])==0\nassert sum_odd([-3,2,5])==2\nassert sum_odd([2,4])==0"),
    ]
    tasks=[]
    for language,source,signature,tests in translations:
        tasks.append(dict(id="translation/"+language,category="translation_to_python",language="python",
                          prompt=f"Translate this code into Python, preserving behavior. Use the exact signature def {signature}: and return only executable code.\n{source}",tests=tests))
    javascript=[
        ("dedup","Write a JavaScript function uniqueStable(xs) returning distinct values in original order. Return executable code only.",
         "assert.deepStrictEqual(uniqueStable([2,1,2,3,1]),[2,1,3]); assert.deepStrictEqual(uniqueStable([]),[]);"),
        ("count","Translate Python into JavaScript with signature countLong(xs,n): def count_long(xs,n): return sum(len(x)>n for x in xs). Return executable JavaScript only.",
         "assert.strictEqual(countLong(['a','ab','abcd'],1),2); assert.strictEqual(countLong([],0),0);"),
        ("debug","Fix JavaScript function sumAll(xs){let s=0; for(let i=0;i<=xs.length;i++) s+=xs[i]; return s;} Return corrected function only.",
         "assert.strictEqual(sumAll([]),0); assert.strictEqual(sumAll([1,-2,3]),2);"),
        ("palindrome","Write JavaScript function isPalindrome(s) ignoring case and ASCII spaces. Return executable code only.",
         "assert.strictEqual(isPalindrome('Never odd or even'),true); assert.strictEqual(isPalindrome('ab'),false); assert.strictEqual(isPalindrome(''),true);"),
    ]
    for name,prompt,tests in javascript:
        tasks.append(dict(id="javascript/"+name,category="javascript",language="javascript",prompt=prompt,tests=tests))
    return tasks
