export function readAmount(account: Uint8Array): bigint {
  const view = new DataView(account.buffer, account.byteOffset, account.byteLength);
  return view.getBigUint64(64);
}
