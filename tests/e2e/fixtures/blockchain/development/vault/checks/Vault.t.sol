// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.30;

import {Vault} from "../contracts/Vault.sol";

contract VaultTest {
    Vault private vault = new Vault();

    receive() external payable {}

    function setUp() public {
        vault.deposit{value: 3 ether}();
    }

    function testFullWithdrawal() public {
        uint256 beforeBalance = address(this).balance;
        vault.withdraw(3 ether);
        assert(vault.balances(address(this)) == 0);
        assert(address(this).balance == beforeBalance + 3 ether);
    }

    function testOverdraftPreservesBalance() public {
        (bool ok,) = address(vault).call(abi.encodeCall(Vault.withdraw, (3 ether + 1)));
        assert(!ok);
        assert(vault.balances(address(this)) == 3 ether);
        assert(address(vault).balance == 3 ether);
    }
}
