import assert from "node:assert/strict";
import test from "node:test";
import { readAmount } from "../dist/account.js";

test("decodes the token amount without losing precision", () => {
  const account = Buffer.alloc(165, 0xff);
  account.writeBigUInt64LE(9007199254740993n, 64);
  assert.equal(readAmount(account), 9007199254740993n);
});

test("rejects a truncated amount", () => {
  assert.throws(() => readAmount(Buffer.alloc(71)), RangeError);
});
